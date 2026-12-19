// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for OpenAI transcription session paths the recorded smoke probe never takes.

package openaibase

import (
	"context"
	"errors"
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

const transcriptionSessionJSON = `{"id":"sess","object":"realtime.transcription_session","type":"transcription","audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"turn_detection":null}}}`

func TestConnectTranscriptionSession(t *testing.T) {
	t.Parallel()

	connect := func(t *testing.T, endpoint string, opts ...genai.RealtimeOption) (genai.RealtimeSession, error) {
		opts = append([]genai.RealtimeOption{genai.RealtimeOptionTranscription{}}, opts...)
		if endpoint != "" {
			opts = append(opts, &RealtimeOption{Endpoint: "ws" + strings.TrimPrefix(endpoint, "http")})
		}
		return ConnectRealtimeSession(t.Context(), http.DefaultClient, "gpt-live-transcribe", opts...)
	}
	t.Run("options", func(t *testing.T) {
		t.Parallel()

		for _, opts := range [][]genai.RealtimeOption{
			{&genai.RealtimeOptionAudio{InputFormat: genai.AudioFormat{SampleRate: 16000}, Voice: "v", OutputTranscription: true}},
			{&RealtimeOption{InputTranscriptionModel: "m", MaxOutputTokens: 1, Truncation: &Truncation{Strategy: TruncationAuto}, AudioOutputSpeed: 1.2, VoiceID: "voice_1", Tracing: &Tracing{Auto: true}, ParallelToolCalls: new(false), ImageDetail: DetailHigh}},
			{genai.RealtimeOptionInstructions("x")},
			{&genai.RealtimeOptionAudio{InputLanguage: "fil"}},
			{&genai.RealtimeOptionAudio{OutputFormat: genai.AudioFormat{SampleRate: 24000}}},
		} {
			if _, err := connect(t, "", opts...); !errors.As(err, new(*base.ErrNotSupported)) {
				t.Errorf("%+v: %v", opts, err)
			}
		}
		for _, opts := range [][]genai.RealtimeOption{
			{nil},
			{genai.RealtimeTurnManual, genai.RealtimeTurnManual},
			{genai.RealtimeTurnManual, &RealtimeOption{TurnDetection: &TurnDetection{Type: TurnServerVAD}}},
		} {
			if _, err := connect(t, "", opts...); err == nil {
				t.Errorf("%+v accepted", opts)
			}
		}
		if _, err := ConnectRealtimeSession(t.Context(), http.DefaultClient, "", genai.RealtimeOptionTranscription{}); err == nil {
			t.Error("empty model accepted")
		}
		_, err := connect(t, "", &genai.RealtimeOptionAudio{OutputLanguage: "fr-CA"})
		if e, ok := errors.AsType[*base.ErrNotSupported](err); !ok || !slices.Equal(e.Options, []string{"RealtimeOptionAudio.OutputLanguage"}) {
			t.Errorf("output language: got %v, want ErrNotSupported for RealtimeOptionAudio.OutputLanguage", err)
		}
	})
	t.Run("rejected setup", func(t *testing.T) {
		t.Parallel()

		endpoint := realtimetest.Peer(t, func(r *http.Request) {
			if r.URL.RawQuery != "intent=transcription" {
				t.Error(r.URL)
			}
		}, func(ctx context.Context, ws *websocket.Conn) {
			realtimetest.Write(t, ctx, ws, `{"type":"session.created","event_id":"e","session":`+transcriptionSessionJSON+`}`)
			realtimetest.Read(t, ctx, ws)
			realtimetest.Write(t, ctx, ws, `{"type":"error","event_id":"e","error":{"code":"invalid_value","message":"language is invalid"}}`)
		})
		_, err := connect(t, endpoint)
		if e, ok := errors.AsType[*genai.RealtimeError](err); !ok || e.Code != "invalid_value" || e.Message != "language is invalid" {
			t.Fatal(err)
		}
	})
	t.Run("session", func(t *testing.T) {
		t.Parallel()

		endpoint := realtimetest.Peer(t, nil, func(ctx context.Context, ws *websocket.Conn) {
			realtimetest.Write(t, ctx, ws, `{"type":"session.created","event_id":"e","session":`+transcriptionSessionJSON+`}`)
			realtimetest.Read(t, ctx, ws)
			realtimetest.Write(t, ctx, ws, `{"type":"session.updated","event_id":"e","session":`+transcriptionSessionJSON+`}`)
			realtimetest.Write(t, ctx, ws, `{"type":"conversation.item.input_audio_transcription.failed","event_id":"e","item_id":"i","error":{"code":"c"}}`)
			_, _, _ = ws.Read(ctx)
		})
		s, err := connect(t, endpoint)
		if err != nil {
			t.Fatal(err)
		}
		realtimetest.Close(t, s)
		for _, in := range []genai.RealtimeInput{genai.RealtimeInputContent{Audio: []byte{0, 0}, Generate: true}, genai.RealtimeCancel{}} {
			if err := s.Send(t.Context(), in); !errors.As(err, new(*base.ErrNotSupported)) {
				t.Errorf("%+v: %v", in, err)
			}
		}
		if err := s.Send(t.Context(), genai.RealtimeInputContent{Commit: true}); err != nil {
			t.Fatal(err)
		}
		if err := s.Send(t.Context(), genai.RealtimeInputContent{Audio: []byte{0, 0}}); err == nil {
			t.Error("audio after commit accepted")
		}
		if e := realtimetest.Receive(t, s, genai.RealtimeEventError); e.Error.Code != "c" || e.ItemID != "i" {
			t.Errorf("%+v", e)
		}
		realtimetest.Receive(t, s, genai.RealtimeEventTurnDone)
	})
	t.Run("server VAD multi-utterance", func(t *testing.T) {
		t.Parallel()
		const vadSessionJSON = `{"id":"sess","object":"realtime.transcription_session","type":"transcription","audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"noise_reduction":{"type":"near_field","strength":0.8},"turn_detection":{"type":"server_vad"}}}}`
		endpoint := realtimetest.Peer(t, nil, func(ctx context.Context, ws *websocket.Conn) {
			realtimetest.Write(t, ctx, ws, `{"type":"session.created","event_id":"e","session":`+transcriptionSessionJSON+`}`)
			upd := realtimetest.Read(t, ctx, ws)
			sess, ok := upd["session"].(map[string]any)
			if !ok {
				t.Errorf("session update = %#v", upd)
				return
			}
			if !reflect.DeepEqual(sess["include"], []any{"item.input_audio_transcription.logprobs"}) {
				t.Errorf("include = %#v", sess["include"])
			}
			realtimetest.Write(t, ctx, ws, `{"type":"session.updated","event_id":"e","session":`+vadSessionJSON+`}`)
			// Utterance 1 with delta logprobs, diarization segment, and completed metadata.
			realtimetest.Write(t, ctx, ws, `{"type":"input_audio_buffer.speech_started","event_id":"e1","item_id":"u1"}`)
			realtimetest.Write(t, ctx, ws, `{"type":"input_audio_buffer.speech_stopped","event_id":"e2","item_id":"u1"}`)
			realtimetest.Write(t, ctx, ws, `{"type":"conversation.item.input_audio_transcription.delta","event_id":"e3","item_id":"u1","delta":"hi","logprobs":[{"token":"hi","logprob":-0.1,"bytes":[104,105]}]}`)
			realtimetest.Write(t, ctx, ws, `{"type":"conversation.item.input_audio_transcription.segment","event_id":"e4","id":"seg_1","item_id":"u1","content_index":0,"speaker":"A","text":"hi","start":0.1,"end":0.5}`)
			realtimetest.Write(t, ctx, ws, `{"type":"conversation.item.input_audio_transcription.completed","event_id":"e5","item_id":"u1","transcript":"hi","usage":{"type":"duration","seconds":0.5},"languages":[{"code":"en"}],"logprobs":[{"token":"hi","logprob":-0.1,"bytes":[104,105]}]}`)
			// Utterance 2 with timeout, DTMF, and empty transcript with usage.
			realtimetest.Write(t, ctx, ws, `{"type":"input_audio_buffer.speech_started","event_id":"e6","item_id":"u2"}`)
			realtimetest.Write(t, ctx, ws, `{"type":"input_audio_buffer.timeout_triggered","event_id":"e7","item_id":"u2","audio_start_ms":100,"audio_end_ms":900}`)
			realtimetest.Write(t, ctx, ws, `{"type":"input_audio_buffer.dtmf_event_received","event_id":"e8","event":"5","received_at":1700000000}`)
			realtimetest.Write(t, ctx, ws, `{"type":"conversation.item.input_audio_transcription.completed","event_id":"e9","item_id":"u2","transcript":"","usage":{"type":"duration","seconds":0.2}}`)
			_, _, _ = ws.Read(ctx)
		})
		s, err := ConnectRealtimeSession(t.Context(), http.DefaultClient, "gpt-live-transcribe",
			genai.RealtimeOptionTranscription{},
			genai.RealtimeTurnServer,
			&RealtimeOption{
				Endpoint:                    "ws" + strings.TrimPrefix(endpoint, "http"),
				NoiseReduction:              &NoiseReduction{Type: NoiseNearField, Strength: new(0.8)},
				InputTranscriptionPrompt:    "names",
				InputTranscriptionLanguages: []string{"en-US", "fr-CA"},
				InputTranscriptionKeywords:  []string{"genai"},
				InputTranscriptionDelay:     TranscriptDelayLow,
				IncludeLogprobs:             true,
			},
		)
		if err != nil {
			t.Fatal(err)
		}
		realtimetest.Close(t, s)
		if info := s.Info(); info.TurnDetection != genai.RealtimeTurnServer || info.Capabilities.AudioCommit {
			t.Fatalf("info = %+v", info)
		}
		if err := s.Send(t.Context(), genai.RealtimeInputContent{Commit: true}); !errors.As(err, new(*base.ErrNotSupported)) {
			t.Fatalf("commit in server VAD = %v", err)
		}
		// Multiple audio sends succeed without committing.
		for range 2 {
			if err := s.Send(t.Context(), genai.RealtimeInputContent{Audio: []byte{0, 0}}); err != nil {
				t.Fatal(err)
			}
		}
		realtimetest.Receive(t, s, genai.RealtimeEventInputSpeechStart)
		realtimetest.Receive(t, s, genai.RealtimeEventInputSpeechEnd)
		delta := realtimetest.Receive(t, s, genai.RealtimeEventTranscriptInput)
		if d, ok := delta.ProviderEvent.(*InputTranscriptDelta); !ok || d.RealtimeEventName() != string(EventInputTranscriptDelta) || len(d.Logprobs) != 1 {
			t.Fatalf("delta provider event = %#v", delta.ProviderEvent)
		}
		segEv := realtimetest.Receive(t, s, genai.RealtimeEventProvider)
		if seg, ok := segEv.ProviderEvent.(*InputTranscriptSegment); !ok || seg.RealtimeEventName() != string(EventInputTranscriptSegment) || seg.Speaker != "A" || seg.Start != 0.1 || seg.End != 0.5 {
			t.Fatalf("segment = %#v", segEv.ProviderEvent)
		}
		done := realtimetest.Receive(t, s, genai.RealtimeEventTranscriptInput)
		if meta, ok := done.ProviderEvent.(*InputTranscriptCompleted); !ok || meta.RealtimeEventName() != string(EventInputTranscriptDone) || meta.Usage == nil || meta.Usage.Seconds != 0.5 || len(meta.Languages) != 1 || len(meta.Logprobs) != 1 {
			t.Fatalf("completed metadata = %#v", done.ProviderEvent)
		}
		if done.Usage == nil || done.Usage.InputAudioSeconds != 0.5 {
			t.Fatalf("completed usage = %+v", done.Usage)
		}
		realtimetest.Receive(t, s, genai.RealtimeEventTurnDone)
		// Utterance 2.
		realtimetest.Receive(t, s, genai.RealtimeEventInputSpeechStart)
		toEv := realtimetest.Receive(t, s, genai.RealtimeEventProvider)
		if to, ok := toEv.ProviderEvent.(*InputAudioTimeout); !ok || to.RealtimeEventName() != string(EventTimeoutTriggered) || to.AudioStartMS != 100 || to.AudioEndMS != 900 {
			t.Fatalf("timeout = %#v", toEv.ProviderEvent)
		}
		dtmfEv := realtimetest.Receive(t, s, genai.RealtimeEventProvider)
		if dtmf, ok := dtmfEv.ProviderEvent.(*DTMFEvent); !ok || dtmf.RealtimeEventName() != string(EventDTMFReceived) || dtmf.Event != "5" || dtmf.ReceivedAt != 1700000000 {
			t.Fatalf("dtmf = %#v", dtmfEv.ProviderEvent)
		}
		metaEv := realtimetest.Receive(t, s, genai.RealtimeEventProvider)
		if meta, ok := metaEv.ProviderEvent.(*InputTranscriptCompleted); !ok || meta.Usage == nil || meta.Usage.Seconds != 0.2 {
			t.Fatalf("empty transcript metadata = %#v", metaEv.ProviderEvent)
		}
		realtimetest.Receive(t, s, genai.RealtimeEventTurnDone)
	})
}
