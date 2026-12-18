// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests session behavior beyond the Qwen Audio realtime recordings.

package alibaba_test

import (
	"bytes"
	"context"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/coder/websocket"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal/internaltest"
	"github.com/maruel/genai/internal/realtimetest"
	"github.com/maruel/genai/providers/alibaba"
)

func testConnectRealtime(t *testing.T) {
	t.Parallel()

	t.Run("valid", func(t *testing.T) {
		u := realtimetest.Peer(t, func(r *http.Request) {
			if r.Header.Get("Authorization") != "Bearer local-test" || r.URL.Query().Get("model") != realtimeFlash {
				t.Error("missing realtime authorization or model")
			}
		}, func(ctx context.Context, ws *websocket.Conn) {
			realtimetest.Write(t, ctx, ws, `{"type":"session.created","session":{"id":"session-1"}}`)
			setup := realtimetest.Read(t, ctx, ws)
			cfg, _ := setup["session"].(map[string]any)
			vad, _ := cfg["turn_detection"].(map[string]any)
			asr, _ := cfg["input_audio_transcription"].(map[string]any)
			out, _ := cfg["output_audio"].(map[string]any)
			if setup["type"] != "session.update" || vad["type"] != "server_vad" || asr["language"] != "fr" || out["language"] != "fr" {
				t.Errorf("unexpected session setup %#v", setup)
			}
			realtimetest.Write(t, ctx, ws, `{"type":"session.updated","session":{"id":"session-1","model":"qwen-audio-3.1-realtime-flash","modalities":["text","audio"],"turn_detection":{"type":"server_vad"}}}`)
			m := realtimetest.Read(t, ctx, ws)
			item, _ := m["item"].(map[string]any)
			parts, _ := item["content"].([]any)
			if m["type"] != "conversation.item.create" || item["role"] != "user" || len(parts) != 1 {
				t.Errorf("unexpected context update %#v", m)
			}
			m = realtimetest.Read(t, ctx, ws)
			if m["type"] != "input_audio_buffer.append" || m["audio"] != "AQI=" {
				t.Errorf("passive text or VAD audio triggered an explicit response: %#v", m)
			}
			realtimetest.Write(t, ctx, ws, `{"type":"input_audio_buffer.speech_started","item_id":"speech-1"}`)
			realtimetest.Write(t, ctx, ws, `{"type":"response.done","response":{"id":"old-answer","status":"cancelled"}}`)
			realtimetest.Write(t, ctx, ws, `{"type":"input_audio_buffer.speech_stopped","item_id":"speech-1"}`)
		})
		c, err := alibaba.New(t.Context(), alibaba.BackendIntl, genai.ProviderOptionAPIKey("local-test"), genai.ProviderOptionModel(realtimeFlash))
		if err != nil {
			t.Fatal(err)
		}
		internaltest.CleanupCloser(t, c)
		s, err := c.ConnectRealtime(t.Context(), &alibaba.RealtimeOption{Endpoint: "ws" + strings.TrimPrefix(u, "http")},
			genai.RealtimeTurnServer, &genai.RealtimeOptionAudio{InputTranscription: true, InputLanguage: "fr-CA", OutputLanguage: "fr-CA"})
		if err != nil {
			t.Fatal(err)
		}
		realtimetest.Close(t, s)
		if info := s.Info(); info.TurnDetection != genai.RealtimeTurnServer || info.Capabilities.AudioCommit {
			t.Fatalf("unexpected server VAD capabilities: %+v", info)
		}
		if err := s.Send(t.Context(), genai.RealtimeInputContent{Text: "Current focus: B."}); err != nil {
			t.Fatal(err)
		}
		pcm := []byte{1, 2}
		if err := s.Send(t.Context(), genai.RealtimeInputContent{Audio: pcm, Commit: true}); err == nil {
			t.Fatal("server VAD accepted an explicit audio commit")
		} else if _, ok := errors.AsType[*base.ErrNotSupported](err); !ok {
			t.Fatal(err)
		}
		if err := s.Send(t.Context(), genai.RealtimeInputContent{Audio: pcm}); err != nil {
			t.Fatal(err)
		}
		realtimetest.Receive(t, s, genai.RealtimeEventInputSpeechStart)
		e := realtimetest.Receive(t, s, genai.RealtimeEventInterrupted)
		if e.ResponseID != "old-answer" {
			t.Fatalf("interrupted response %q", e.ResponseID)
		}
		realtimetest.Receive(t, s, genai.RealtimeEventGenerationDone)
		realtimetest.Receive(t, s, genai.RealtimeEventTurnDone)
		realtimetest.Receive(t, s, genai.RealtimeEventInputSpeechEnd)
	})
	t.Run("SendRaw", func(t *testing.T) {
		// A buffer clear, which the session never sends.
		raw := []byte(`{"type":"input_audio_buffer.clear"}`)
		type frame struct {
			typ  websocket.MessageType
			data []byte
		}
		got := make(chan frame, 1)
		u := realtimetest.Peer(t, nil, func(ctx context.Context, ws *websocket.Conn) {
			realtimetest.Write(t, ctx, ws, `{"type":"session.created","session":{"id":"session-1"}}`)
			realtimetest.Read(t, ctx, ws)
			realtimetest.Write(t, ctx, ws, `{"type":"session.updated","session":{"id":"session-1","model":"qwen-audio-3.1-realtime-flash","modalities":["text","audio"],"turn_detection":{"type":"server_vad"}}}`)
			typ, b, err := ws.Read(ctx)
			if err != nil {
				t.Error(err)
			}
			got <- frame{typ, b}
		})
		c, err := alibaba.New(t.Context(), alibaba.BackendIntl, genai.ProviderOptionAPIKey("local-test"), genai.ProviderOptionModel(realtimeFlash))
		if err != nil {
			t.Fatal(err)
		}
		internaltest.CleanupCloser(t, c)
		s, err := c.ConnectRealtime(t.Context(), &alibaba.RealtimeOption{Endpoint: "ws" + strings.TrimPrefix(u, "http")})
		if err != nil {
			t.Fatal(err)
		}
		realtimetest.Close(t, s)
		rs, ok := s.(*alibaba.RealtimeSession)
		if !ok {
			t.Fatalf("session type %T", s)
		}
		if err := rs.SendRaw(t.Context(), raw); err != nil {
			t.Fatal(err)
		}
		if f := <-got; f.typ != websocket.MessageText || !bytes.Equal(f.data, raw) {
			t.Fatalf("peer received %v %q, want text %q", f.typ, f.data, raw)
		}
	})
	t.Run("tool hints", func(t *testing.T) {
		// Calls block the response, so ReadOnly and Async leave the declaration unchanged.
		got := make(chan string, 1)
		u := realtimetest.Peer(t, nil, func(ctx context.Context, ws *websocket.Conn) {
			realtimetest.Write(t, ctx, ws, `{"type":"session.created","session":{"id":"session-1"}}`)
			_, b, err := ws.Read(ctx)
			if err != nil {
				t.Error(err)
			}
			var setup struct {
				Session struct {
					Tools jsontext.Value `json:"tools"`
				} `json:"session"`
			}
			if err := json.Unmarshal(b, &setup); err != nil {
				t.Error(err)
			}
			got <- string(setup.Session.Tools)
			realtimetest.Write(t, ctx, ws, `{"type":"session.updated","session":{"id":"session-1","model":"qwen-audio-3.1-realtime-flash","modalities":["text","audio"],"turn_detection":{"type":"server_vad"}}}`)
		})
		c, err := alibaba.New(t.Context(), alibaba.BackendIntl, genai.ProviderOptionAPIKey("local-test"), genai.ProviderOptionModel(realtimeFlash))
		if err != nil {
			t.Fatal(err)
		}
		internaltest.CleanupCloser(t, c)
		schema := []byte(`{"type":"object"}`)
		tools := &genai.RealtimeOptionTools{Tools: []genai.RealtimeTool{
			{Name: "sync", Description: "Looks up.", InputSchemaOverride: schema},
			{Name: "hinted", Description: "Looks up.", InputSchemaOverride: schema, ReadOnly: true, Async: true},
		}}
		s, err := c.ConnectRealtime(t.Context(), &alibaba.RealtimeOption{Endpoint: "ws" + strings.TrimPrefix(u, "http")}, tools)
		if err != nil {
			t.Fatal(err)
		}
		realtimetest.Close(t, s)
		want := `[{"type":"function","function":{"name":"sync","description":"Looks up.","parameters":{"type":"object"}}},{"type":"function","function":{"name":"hinted","description":"Looks up.","parameters":{"type":"object"}}}]`
		if g := <-got; g != want {
			t.Fatalf("tools %s, want %s", g, want)
		}
	})
	t.Run("error", func(t *testing.T) {
		t.Run("unsupported output rate", func(t *testing.T) {
			c, err := alibaba.New(t.Context(), alibaba.BackendIntl, genai.ProviderOptionAPIKey("local-test"), genai.ProviderOptionModel(realtimeFlash))
			if err != nil {
				t.Fatal(err)
			}
			internaltest.CleanupCloser(t, c)
			_, err = c.ConnectRealtime(t.Context(), &genai.RealtimeOptionAudio{OutputFormat: genai.AudioFormat{SampleRate: 48000}})
			if e, ok := errors.AsType[*base.ErrNotSupported](err); !ok || !slices.Equal(e.Options, []string{"RealtimeOptionAudio.OutputFormat"}) {
				t.Fatalf("ConnectRealtime() = %v", err)
			}
		})
		t.Run("unlisted output language", func(t *testing.T) {
			c, err := alibaba.New(t.Context(), alibaba.BackendIntl, genai.ProviderOptionAPIKey("local-test"), genai.ProviderOptionModel(realtimeFlash))
			if err != nil {
				t.Fatal(err)
			}
			internaltest.CleanupCloser(t, c)
			_, err = c.ConnectRealtime(t.Context(), &genai.RealtimeOptionAudio{OutputLanguage: "nl-BE"})
			if e, ok := errors.AsType[*base.ErrNotSupported](err); !ok || !slices.Equal(e.Options, []string{"RealtimeOptionAudio.OutputLanguage"}) {
				t.Fatalf("ConnectRealtime() = %v", err)
			}
		})
		for _, tc := range []struct {
			name  string
			event string
			err   string
		}{
			{"missing delta", `{"type":"response.text.delta","response_id":"response-1","item_id":"item-1"}`, "alibaba realtime text event omitted text"},
			{"missing error", `{"type":"error"}`, "invalid alibaba realtime error payload"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				u := realtimetest.Peer(t, nil, func(ctx context.Context, ws *websocket.Conn) {
					realtimetest.Write(t, ctx, ws, `{"type":"session.created","session":{"id":"session-1"}}`)
					realtimetest.Read(t, ctx, ws)
					realtimetest.Write(t, ctx, ws, `{"type":"session.updated","session":{"id":"session-1","model":"qwen-audio-3.1-realtime-flash","modalities":["text","audio"],"turn_detection":{"type":"server_vad"}}}`)
					realtimetest.Write(t, ctx, ws, tc.event)
				})
				c, err := alibaba.New(t.Context(), alibaba.BackendIntl, genai.ProviderOptionAPIKey("local-test"), genai.ProviderOptionModel(realtimeFlash))
				if err != nil {
					t.Fatal(err)
				}
				internaltest.CleanupCloser(t, c)
				s, err := c.ConnectRealtime(t.Context(), &alibaba.RealtimeOption{Endpoint: "ws" + strings.TrimPrefix(u, "http")})
				if err != nil {
					t.Fatal(err)
				}
				realtimetest.Close(t, s)
				var terminal error
				for e, err := range s.Receive(t.Context()) {
					if terminal != nil || err == nil || err.Error() != tc.err {
						t.Fatalf("received event %v and error %v, want one terminal error %q", e.Kind, err, tc.err)
					}
					terminal = err
				}
				if terminal == nil {
					t.Fatal("expected a terminal error")
				}
				if err := s.Send(t.Context(), genai.RealtimeInputContent{Text: "test"}); !errors.Is(err, terminal) {
					t.Fatalf("Send after malformed event returned %v, want %v", err, terminal)
				}
			})
		}
	})
}
