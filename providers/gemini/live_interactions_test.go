// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests Gemini Live Interactions sessions against a scripted WebSocket peer.

package gemini_test

import (
	"context"
	"encoding/base64"
	"errors"
	"io"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/coder/websocket"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal/realtimetest"
	"github.com/maruel/genai/providers/gemini"
)

func TestIsLiveInteractionKeepalive(t *testing.T) {
	t.Parallel()

	for in, want := range map[string]bool{
		`{"event_type":"input.audio.append","data":"AAAAAA=="}`:  true,
		`{"event_type":"input.audio.append","data":"AAEAAA=="}`:  false,
		`{"event_type":"output.audio.append","data":"AAAAAA=="}`: false,
		`{"event_type":"input.audio.append"}`:                    false,
		`not json`:                                               false,
	} {
		if got := isLiveInteractionKeepalive(websocket.MessageText, []byte(in)); got != want {
			t.Errorf("isLiveInteractionKeepalive(%s) = %v, want %v", in, got, want)
		}
	}
}

func TestLiveInteractionSession(t *testing.T) {
	t.Parallel()

	t.Run("keepalive", func(t *testing.T) {
		t.Parallel()

		// The model paces its output on input audio, so an idle caller still
		// streams silence, and Close ends the interaction.
		first := make(chan struct{})
		done := make(chan struct{})
		endpoint := interactionPeer(t, func(ctx context.Context, ws *websocket.Conn) {
			defer close(done)
			m := realtimetest.Read(t, ctx, ws)
			b64, _ := m["data"].(string)
			data, _ := base64.StdEncoding.DecodeString(b64)
			if m["event_type"] != "input.audio.append" || len(data) != 3200 || strings.Trim(string(data), "\x00") != "" {
				t.Errorf("keepalive=%v", m)
			}
			close(first)
			for {
				if m := realtimetest.Read(t, ctx, ws); m["event_type"] != "input.audio.append" {
					if m["event_type"] != "interaction.complete" {
						t.Errorf("close sent %v", m)
					}
					return
				}
			}
		})
		s, err := liveClientForModel(t, "gemini-live-duplex-1").ConnectRealtime(t.Context(), &gemini.RealtimeOption{Endpoint: endpoint})
		if err != nil {
			t.Fatal(err)
		}
		if info := s.Info(); info.ID != "v1_test" || !slices.Equal(info.InputModalities, []genai.Modality{genai.ModalityAudio, genai.ModalityImage}) || info.TurnDetection != genai.RealtimeTurnDuplex || !info.Capabilities.TurnEvents {
			t.Fatalf("info=%+v", info)
		}
		select {
		case <-first:
		case <-t.Context().Done():
			t.Fatal("no keepalive")
		}
		if err := s.Close(); err != nil {
			t.Fatal(err)
		}
		<-done
	})
	t.Run("events", func(t *testing.T) {
		t.Parallel()

		endpoint := interactionPeer(t, func(ctx context.Context, ws *websocket.Conn) {
			realtimetest.Write(t, ctx, ws, `{"events":[`+
				`{"event_type":"interaction.status_update","interaction_id":"v1_test","status":"in_progress"},`+
				`{"event_type":"output.transcript.start","source":"user","transcript_id":"tr_0"},`+
				`{"event_type":"output.transcript.delta","text":"maybe","transcript_id":"tr_0","transcription_type":"interim"},`+
				`{"event_type":"output.transcript.delta","text":"hi","transcript_id":"tr_0","transcription_type":"final"},`+
				`{"event_type":"output.transcript.stop","transcript_id":"tr_0"},`+
				`{"event_type":"step.start","index":0,"step":{"type":"model_output"}},`+
				`{"event_type":"interaction.status_update","interaction_id":"v1_test","status":"idle","usage":{"total_input_tokens":3,"total_tokens":3,"total_audio_seconds":2}},`+
				`{"event_type":"interaction.requires_reconnection"}]}`)
			realtimetest.Write(t, ctx, ws, `{"event_type":"interaction.status_update","interaction_id":"v1_test","status":"idle","usage":{"total_input_tokens":5,"total_tokens":5,"total_audio_seconds":2}}`)
			realtimetest.Write(t, ctx, ws, `{"event_type":"error","error":{"code":"invalid_request","message":"turn is malformed"}}`)
		})
		s, err := liveClientForModel(t, "gemini-live-duplex-1").ConnectRealtime(t.Context(), &gemini.RealtimeOption{Endpoint: endpoint})
		if err != nil {
			t.Fatal(err)
		}
		realtimetest.Close(t, s)
		var got []string
		var usage []int64
		for e, err := range s.Receive(t.Context()) {
			if err != nil {
				var re *genai.RealtimeError
				if !errors.As(err, &re) || re.Code != "invalid_request" || re.Message != "turn is malformed" {
					t.Fatalf("err=%v", err)
				}
				break
			}
			k := string(e.Kind) + ":" + e.Content.Text
			if e.Content.Final {
				k += "(final)"
			}
			got = append(got, k)
			if e.Usage != nil {
				usage = append(usage, e.Usage.InputTokens)
			}
		}
		want := "input_transcript:hi input_transcript:hi(final) usage: generation_done: turn_done: provider: usage:"
		if s := strings.Join(got, " "); s != want || len(usage) != 2 || usage[0] != 3 || usage[1] != 2 {
			t.Fatalf("events=%q usage=%v, want %q", s, usage, want)
		}
	})
	t.Run("final usage", func(t *testing.T) {
		t.Parallel()

		// Ending the interaction yields its last usage before Close returns.
		for name, resumable := range map[string]bool{"close": false, "complete": true} {
			t.Run(name, func(t *testing.T) {
				t.Parallel()
				endpoint := interactionPeer(t, func(ctx context.Context, ws *websocket.Conn) {
					realtimetest.Write(t, ctx, ws, `{"event_type":"interaction.requires_reconnection"}`)
					for {
						m := realtimetest.Read(t, ctx, ws)
						if m["event_type"] == "input.audio.append" {
							continue
						}
						if m["event_type"] != "interaction.complete" {
							t.Errorf("sent %v", m)
						}
						break
					}
					realtimetest.Write(t, ctx, ws, `{"event_type":"interaction.completed","usage":{"total_audio_seconds":3}}`)
				})
				rt, err := liveClientForModel(t, "gemini-live-duplex-1").ConnectRealtime(t.Context(), &gemini.RealtimeOption{Endpoint: endpoint, SessionResumption: resumable})
				if err != nil {
					t.Fatal(err)
				}
				receiving := make(chan struct{})
				usage := make(chan float64, 1)
				ended := make(chan error, 1)
				go func() {
					for e, err := range rt.Receive(t.Context()) {
						if err != nil {
							ended <- err
							return
						}
						if _, ok := e.ProviderEvent.(*gemini.GoAway); ok {
							close(receiving)
						}
						if e.Usage != nil {
							usage <- e.Usage.InputAudioSeconds
						}
					}
				}()
				<-receiving
				if resumable {
					s, ok := rt.(*gemini.LiveInteractionSession)
					if !ok {
						t.Fatalf("session is %T", rt)
					}
					if err := s.Complete(t.Context()); err != nil {
						t.Fatal(err)
					}
				}
				if err := rt.Close(); err != nil {
					t.Fatal(err)
				}
				select {
				case u := <-usage:
					if u != 3 {
						t.Errorf("usage %v", u)
					}
				default:
					t.Error("Close returned before the final usage")
				}
				if err := <-ended; !errors.Is(err, io.EOF) {
					t.Errorf("receive ended with %v", err)
				}
			})
		}
	})
	t.Run("frame", func(t *testing.T) {
		t.Parallel()

		// An image Doc is one video frame. Text and non-image documents are
		// refused locally.
		done := make(chan struct{})
		endpoint := interactionPeer(t, func(ctx context.Context, ws *websocket.Conn) {
			defer close(done)
			for {
				m := realtimetest.Read(t, ctx, ws)
				switch m["event_type"] {
				case "input.audio.append":
					continue
				case "input.video.append":
					if m["mime_type"] != "image/png" || m["data"] != base64.StdEncoding.EncodeToString([]byte("png")) {
						t.Errorf("frame=%v", m)
					}
					continue
				case "interaction.complete":
				default:
					t.Errorf("sent %v", m)
				}
				return
			}
		})
		s, err := liveClientForModel(t, "gemini-live-duplex-1").ConnectRealtime(t.Context(), &gemini.RealtimeOption{Endpoint: endpoint})
		if err != nil {
			t.Fatal(err)
		}
		if err := s.Send(t.Context(), genai.RealtimeInputContent{Doc: genai.Doc{Src: strings.NewReader("png"), Filename: "frame.png"}, Generate: true}); err != nil {
			t.Fatal(err)
		}
		for _, in := range []genai.RealtimeInputContent{
			{Doc: genai.Doc{Src: strings.NewReader("png"), Filename: "frame.png"}, Text: "What is it?"},
			{Doc: genai.Doc{Src: strings.NewReader("%PDF"), Filename: "doc.pdf"}},
		} {
			if _, ok := errors.AsType[*base.ErrNotSupported](s.Send(t.Context(), in)); !ok {
				t.Fatalf("Send(%s) accepted", in.Doc.GetFilename())
			}
		}
		if err := s.Close(); err != nil {
			t.Fatal(err)
		}
		<-done
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()

		// The duplex model decides when to speak; a requested turn mode is refused before dialing.
		_, err := liveClientForModel(t, "gemini-live-duplex-1").ConnectRealtime(t.Context(), genai.RealtimeTurnServer, &gemini.RealtimeOption{Endpoint: "ws://127.0.0.1:1/"})
		if err == nil || !strings.Contains(err.Error(), "RealtimeTurnDetection") {
			t.Fatalf("err=%v", err)
		}
	})
}

// interactionPeer answers interaction.create before running script, then the
// client's close handshake.
func interactionPeer(t *testing.T, script func(context.Context, *websocket.Conn)) string {
	u := realtimetest.Peer(t, func(r *http.Request) {
		if r.Header.Get("X-Goog-Api-Key") != "test-live-key" {
			t.Error("missing header authentication")
		}
	}, func(ctx context.Context, ws *websocket.Conn) {
		if m := realtimetest.Read(t, ctx, ws); m["event_type"] != "interaction.create" || m["store"] != false || m["model"] != "gemini-live-duplex-1" {
			t.Errorf("create=%v", m)
			return
		}
		realtimetest.Write(t, ctx, ws, `{"event_type":"interaction.created","interaction_id":"v1_test"}`)
		script(ctx, ws)
		_, _, _ = ws.Read(ctx)
	})
	return "ws" + strings.TrimPrefix(u, "http")
}
