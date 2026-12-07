// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for OpenAI realtime session options, setup validation, and provider events.

package openaibase

import (
	"bytes"
	"context"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"math"
	"net/http"
	"reflect"
	"strings"
	"testing"

	"github.com/coder/websocket"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal/internaltest"
	"github.com/maruel/genai/internal/realtimetest"
)

func TestRealtimeOption(t *testing.T) {
	t.Parallel()
	t.Run("Validate", func(t *testing.T) {
		t.Parallel()
		t.Run("error", func(t *testing.T) {
			t.Parallel()
			for _, tc := range []struct {
				name string
				opt  RealtimeOption
			}{
				{"speed low", RealtimeOption{AudioOutputSpeed: 0.2}},
				{"speed high", RealtimeOption{AudioOutputSpeed: 1.6}},
				{"speed nan", RealtimeOption{AudioOutputSpeed: math.NaN()}},
				{"noise type", RealtimeOption{NoiseReduction: &NoiseReduction{Type: "other"}}},
				{"noise strength", RealtimeOption{NoiseReduction: &NoiseReduction{Type: NoiseNearField, Strength: new(1.5)}}},
				{"turn type", RealtimeOption{TurnDetection: &TurnDetection{Type: "other"}}},
				{"server vad eagerness", RealtimeOption{TurnDetection: &TurnDetection{Type: TurnServerVAD, Eagerness: EagernessLow}}},
				{"server vad threshold", RealtimeOption{TurnDetection: &TurnDetection{Type: TurnServerVAD, Threshold: new(-0.1)}}},
				{"server vad prefix", RealtimeOption{TurnDetection: &TurnDetection{Type: TurnServerVAD, PrefixPaddingMS: new(int64(-1))}}},
				{"server vad silence", RealtimeOption{TurnDetection: &TurnDetection{Type: TurnServerVAD, SilenceDurationMS: new(int64(-1))}}},
				{"server vad idle", RealtimeOption{TurnDetection: &TurnDetection{Type: TurnServerVAD, IdleTimeoutMS: new(int64(0))}}},
				{"semantic vad threshold", RealtimeOption{TurnDetection: &TurnDetection{Type: TurnSemanticVAD, Threshold: new(0.5)}}},
				{"semantic vad eagerness", RealtimeOption{TurnDetection: &TurnDetection{Type: TurnSemanticVAD, Eagerness: "invalid"}}},
				{"delay", RealtimeOption{InputTranscriptionDelay: "invalid"}},
				{"empty lang", RealtimeOption{InputTranscriptionLanguages: []string{""}}},
				{"non iso lang", RealtimeOption{InputTranscriptionLanguages: []string{"fil"}}},
				{"empty keyword", RealtimeOption{InputTranscriptionKeywords: []string{""}}},
				{"tracing both", RealtimeOption{Tracing: &Tracing{Auto: true, WorkflowName: "wf"}}},
				{"tracing empty", RealtimeOption{Tracing: &Tracing{}}},
				{"tracing invalid json", RealtimeOption{Tracing: &Tracing{Metadata: jsontext.Value("{")}}},
				{"image detail", RealtimeOption{ImageDetail: "ultra"}},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()
					if err := tc.opt.Validate(); err == nil {
						t.Fatalf("expected error for %+v", tc.opt)
					}
				})
			}
		})
	})
}

func TestConnectRealtimeSession(t *testing.T) {
	t.Parallel()
	t.Run("conflicts", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name string
			opts []genai.RealtimeOption
		}{
			{"voice and voice id", []genai.RealtimeOption{&genai.RealtimeOptionAudio{Voice: "marin"}, &RealtimeOption{VoiceID: "voice_1"}}},
			{"speed with text", []genai.RealtimeOption{genai.Modalities{genai.ModalityText}, &RealtimeOption{AudioOutputSpeed: 1.2}}},
			{"manual and turn detection", []genai.RealtimeOption{genai.RealtimeTurnManual, &RealtimeOption{TurnDetection: &TurnDetection{Type: TurnSemanticVAD}}}},
			{"transcription extras without flag", []genai.RealtimeOption{&RealtimeOption{InputTranscriptionPrompt: "p"}}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				if _, err := ConnectRealtimeSession(t.Context(), http.DefaultClient, "gpt-realtime", tc.opts...); err == nil {
					t.Fatal("expected error")
				}
			})
		}
		if _, err := ConnectRealtimeSession(t.Context(), http.DefaultClient, "gpt-realtime", genai.Modalities{genai.ModalityText}, &RealtimeOption{AudioOutputSpeed: 1.2}); !errors.As(err, new(*base.ErrNotSupported)) {
			t.Fatalf("expected ErrNotSupported, got %v", err)
		}
	})

	t.Run("controls image detail and provider events", func(t *testing.T) {
		t.Parallel()
		imageDetailCh := make(chan string, 1)
		endpoint := realtimetest.Peer(t, nil, func(ctx context.Context, ws *websocket.Conn) {
			realtimetest.Write(t, ctx, ws, `{"type":"session.created","event_id":"e0","session":{"id":"sess_1","type":"realtime","instructions":"","output_modalities":["audio"],"audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"turn_detection":null,"transcription":null},"output":{"format":{"type":"audio/pcm","rate":24000}}},"tools":[]}}`)
			upd := realtimetest.Read(t, ctx, ws)
			sess, ok := upd["session"].(map[string]any)
			if !ok {
				t.Errorf("unexpected setup %#v", upd)
				return
			}
			// Echo back the requested session with ID so acceptSetup validates every field.
			sess["id"] = "sess_1"
			b, err := json.Marshal(map[string]any{"type": "session.updated", "event_id": "e1", "session": sess})
			if err != nil {
				t.Error(err)
				return
			}
			realtimetest.Write(t, ctx, ws, string(b))
			// Read the image item sent by the client.
			itemMsg := realtimetest.Read(t, ctx, ws)
			item := internaltest.AssertType[map[string]any](t, itemMsg["item"])
			content := internaltest.AssertType[[]any](t, item["content"])
			part := internaltest.AssertType[map[string]any](t, content[0])
			detail, _ := part["detail"].(string)
			imageDetailCh <- detail
			// Emit newly surfaced server events.
			realtimetest.Write(t, ctx, ws, `{"type":"conversation.item.input_audio_transcription.delta","event_id":"e2","item_id":"i1","delta":"hi","logprobs":[{"token":"hi","logprob":-0.2}]}`)
			realtimetest.Write(t, ctx, ws, `{"type":"conversation.item.input_audio_transcription.completed","event_id":"e3","item_id":"i1","transcript":"hi","usage":{"type":"tokens","input_tokens":2,"output_tokens":1,"total_tokens":3},"languages":[{"code":"en"}]}`)
			realtimetest.Write(t, ctx, ws, `{"type":"conversation.item.input_audio_transcription.segment","event_id":"e4","id":"seg_1","item_id":"i1","content_index":0,"speaker":"B","text":"hi","start":0.2,"end":0.9}`)
			realtimetest.Write(t, ctx, ws, `{"type":"input_audio_buffer.dtmf_event_received","event_id":"e5","event":"#","received_at":1700000001}`)
			realtimetest.Write(t, ctx, ws, `{"type":"input_audio_buffer.timeout_triggered","event_id":"e6","item_id":"i2","audio_start_ms":10,"audio_end_ms":20}`)
			realtimetest.Write(t, ctx, ws, `{"type":"output_audio_buffer.started","event_id":"e7","response_id":"resp_1"}`)
			realtimetest.Write(t, ctx, ws, `{"type":"output_audio_buffer.stopped","event_id":"e8","response_id":"resp_1"}`)
			realtimetest.Write(t, ctx, ws, `{"type":"output_audio_buffer.cleared","event_id":"e9","response_id":"resp_1"}`)
			_, _, _ = ws.Read(ctx)
		})
		s, err := ConnectRealtimeSession(t.Context(), http.DefaultClient, "gpt-realtime",
			&genai.RealtimeOptionAudio{InputTranscription: true},
			&RealtimeOption{
				Endpoint:                    "ws" + strings.TrimPrefix(endpoint, "http"),
				InputTranscriptionModel:     "gpt-transcribe",
				InputTranscriptionPrompt:    "tech terms",
				InputTranscriptionLanguages: []string{"en-US"},
				InputTranscriptionKeywords:  []string{"Go"},
				InputTranscriptionDelay:     TranscriptDelayMinimal,
				IncludeLogprobs:             true,
				NoiseReduction:              &NoiseReduction{Type: NoiseFarField, Strength: new(0.5)},
				TurnDetection:               &TurnDetection{Type: TurnSemanticVAD, CreateResponse: new(false), Eagerness: EagernessHigh},
				AudioOutputSpeed:            1.25,
				VoiceID:                     "voice_custom",
				Tracing:                     &Tracing{Auto: true},
				ParallelToolCalls:           new(false),
				ImageDetail:                 DetailHigh,
			},
		)
		if err != nil {
			t.Fatal(err)
		}
		realtimetest.Close(t, s)
		if err := s.Send(t.Context(), genai.RealtimeInputContent{
			Doc: genai.Doc{Filename: "img.png", Src: bytes.NewReader([]byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'})},
		}); err != nil {
			t.Fatal(err)
		}
		if detail := <-imageDetailCh; detail != string(DetailHigh) {
			t.Fatalf("image detail = %q, want %q", detail, DetailHigh)
		}
		ev := realtimetest.Receive(t, s, genai.RealtimeEventTranscriptInput)
		if d, ok := ev.ProviderEvent.(*InputTranscriptDelta); !ok || len(d.Logprobs) != 1 {
			t.Fatalf("delta meta = %#v", ev.ProviderEvent)
		}
		ev = realtimetest.Receive(t, s, genai.RealtimeEventTranscriptInput)
		if c, ok := ev.ProviderEvent.(*InputTranscriptCompleted); !ok || c.Usage == nil || c.Usage.TotalTokens != 3 || !reflect.DeepEqual(c.Languages, []TranscriptionLanguage{{Code: "en"}}) {
			t.Fatalf("completed meta = %#v", ev.ProviderEvent)
		}
		ev = realtimetest.Receive(t, s, genai.RealtimeEventProvider)
		if seg, ok := ev.ProviderEvent.(*InputTranscriptSegment); !ok || seg.Speaker != "B" || seg.ID != "seg_1" {
			t.Fatalf("segment = %#v", ev.ProviderEvent)
		}
		ev = realtimetest.Receive(t, s, genai.RealtimeEventProvider)
		if dtmf, ok := ev.ProviderEvent.(*DTMFEvent); !ok || dtmf.Event != "#" {
			t.Fatalf("dtmf = %#v", ev.ProviderEvent)
		}
		ev = realtimetest.Receive(t, s, genai.RealtimeEventProvider)
		if to, ok := ev.ProviderEvent.(*InputAudioTimeout); !ok || to.AudioStartMS != 10 || to.AudioEndMS != 20 {
			t.Fatalf("timeout = %#v", ev.ProviderEvent)
		}
		for _, wantType := range []EventType{EventOutputAudioBufferStarted, EventOutputAudioBufferStopped, EventOutputAudioBufferCleared} {
			ev = realtimetest.Receive(t, s, genai.RealtimeEventProvider)
			if buf, ok := ev.ProviderEvent.(*OutputAudioBufferEvent); !ok || buf.Type != wantType || buf.RealtimeEventName() != string(wantType) || buf.ResponseID != "resp_1" {
				t.Fatalf("output buffer event = %#v, want %q", ev.ProviderEvent, wantType)
			}
		}
	})
}
