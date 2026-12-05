// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests dedicated live-ASR clients and sessions against native WebSocket peers.

package llamacpp_test

import (
	"context"
	"errors"
	"net/http"
	"testing"

	"github.com/coder/websocket"
	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/internaltest"
	"github.com/maruel/genai/internal/realtimetest"
	"github.com/maruel/genai/providers/llamacpp"
)

// The transcription acknowledgement is distinct from a conversational session.
// Source: ggml-org/llama.cpp v1.1.1, 1579b02545274244eb159d204218d8dfab37baf0,
// tools/server/server-realtime.cpp, realtime_conversation::session_json.
// ID/model are representative dynamic values; all native keys are retained.
const nativeTranscriptionSession = `{"type":"session.created","session":{"id":"sess_native","object":"realtime.transcription_session","type":"transcription","audio":{"input":{"format":{"type":"audio/pcm","rate":16000},"transcription":{"model":"native-asr","language":null,"prompt":""},"turn_detection":null}}}}`

func testClientConnectTranscriptionRaw(t *testing.T) {
	t.Parallel()
	t.Run("native deltas and explicit drain", func(t *testing.T) {
		t.Parallel()
		if internal.BeLenient {
			t.Fatal("native handshake requires strict decoding")
		}
		endpoint := realtimetest.Peer(t, func(r *http.Request) {
			if r.URL.RawQuery != "intent=transcription" {
				t.Error(r.URL)
			}
		}, func(ctx context.Context, ws *websocket.Conn) {
			realtimetest.Write(t, ctx, ws, nativeTranscriptionSession)
			m := realtimetest.Read(t, ctx, ws)
			if m["type"] != "session.update" {
				t.Error(m)
			}
			session := internaltest.AssertType[map[string]any](t, m["session"])
			audio := internaltest.AssertType[map[string]any](t, session["audio"])
			input := internaltest.AssertType[map[string]any](t, audio["input"])
			transcription := internaltest.AssertType[map[string]any](t, input["transcription"])
			if transcription["prompt"] != "" {
				t.Errorf("prompt reset was omitted: %v", transcription)
			}
			m = realtimetest.Read(t, ctx, ws)
			if m["type"] != "input_audio_buffer.append" {
				t.Error(m)
			}
			realtimetest.Write(t, ctx, ws, `{"type":"conversation.item.input_audio_transcription.delta","item_id":"u","delta":"hello"}`)
			m = realtimetest.Read(t, ctx, ws)
			if m["final"] != true {
				t.Error(m)
			}
			realtimetest.Write(t, ctx, ws, `{"type":"conversation.item.input_audio_transcription.completed","item_id":"u","transcript":"Hello."}`)
		})
		s, err := realtimeClient(t, endpoint).ConnectTranscriptionRaw(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := s.Close(); err != nil {
				t.Error(err)
			}
		})
		if s.Initial.Session == nil || s.Initial.Session.ID != "sess_native" || s.Initial.Session.Object != llamacpp.ObjectTranscriptionSession || s.Initial.Session.Audio.Input.Format.Rate != 16000 || s.Initial.Session.Audio.Input.Transcription == nil || s.Initial.Session.Audio.Input.Transcription.Model != "native-asr" {
			t.Fatalf("native session %+v", s.Initial)
		}
		if err := s.Send(t.Context(), nil); err == nil {
			t.Fatal("nil native message accepted")
		}
		update := &llamacpp.SessionUpdate{Audio: llamacpp.SessionUpdateAudio{Input: llamacpp.SessionUpdateAudioInput{
			Transcription: llamacpp.SessionUpdateTranscription{Prompt: new("")},
		}}}
		if err := s.Update(t.Context(), update); err != nil {
			t.Fatal(err)
		}
		if err := s.Send(t.Context(), &llamacpp.ClientMessage{Type: llamacpp.EventAudioAppend, Audio: []byte{0, 0}}); err != nil {
			t.Fatal(err)
		}
		event, err := s.Receive(t.Context())
		if err != nil || event.Type != llamacpp.EventInputTranscriptDelta || event.ItemID != "u" || event.Delta != "hello" {
			t.Fatalf("native delta %+v: %v", event, err)
		}
		if err := s.Send(t.Context(), &llamacpp.ClientMessage{Type: llamacpp.EventAudioCommit, Final: true}); err != nil {
			t.Fatal(err)
		}
		event, err = s.Receive(t.Context())
		if err != nil || event.Type != llamacpp.EventInputTranscriptDone || event.ItemID != "u" || event.Transcript != "Hello." {
			t.Fatalf("native completed event %+v: %v", event, err)
		}
		cause := errors.New("caller ended native session")
		s.Abort(cause)
		if _, err := s.Receive(t.Context()); !errors.Is(err, cause) {
			t.Fatalf("abort cause %v", err)
		}
	})
	t.Run("realtime session rejections", func(t *testing.T) {
		// The recorded smoke probe covers the exchange; this covers inputs the
		// probe never sends.
		t.Parallel()
		endpoint := realtimetest.Peer(t, nil, func(ctx context.Context, ws *websocket.Conn) {
			realtimetest.Write(t, ctx, ws, nativeTranscriptionSession)
			for {
				if _, _, err := ws.Read(ctx); err != nil {
					return
				}
			}
		})
		c := realtimeClient(t, endpoint)
		for _, opts := range [][]genai.RealtimeOption{
			{genai.RealtimeOptionTranscription{}, genai.RealtimeOptionInstructions("x")},
			{genai.RealtimeOptionTranscription{}, &genai.RealtimeOptionAudio{InputLanguage: "fr"}},
			{&genai.RealtimeOptionAudio{InputTranscription: true}},
		} {
			if _, err := c.ConnectRealtime(t.Context(), opts...); !errors.As(err, new(*base.ErrNotSupported)) {
				t.Errorf("%+v: %v", opts, err)
			}
		}
		s, err := c.ConnectRealtime(t.Context(), genai.RealtimeOptionTranscription{})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = s.Close() })
		if err := s.Send(t.Context(), genai.RealtimeInputContent{Audio: []byte{0, 0}, Generate: true}); !errors.As(err, new(*base.ErrNotSupported)) {
			t.Errorf("generate: %v", err)
		}
		if err := s.Send(t.Context(), genai.RealtimeInputContent{Commit: true}); err != nil {
			t.Fatal(err)
		}
		if err := s.Send(t.Context(), genai.RealtimeInputContent{Audio: []byte{0, 0}}); err == nil {
			t.Error("audio after commit accepted")
		}
	})
}
