// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the Gemini provider client.

package gemini_test

import (
	"bytes"
	"context"
	_ "embed"
	"encoding/base64"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"iter"
	"maps"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"testing/iotest"
	"testing/synctest"
	"time"

	"github.com/coder/websocket"
	"github.com/google/go-cmp/cmp"
	"github.com/maruel/roundtrippers"
	"gopkg.in/dnaeon/go-vcr.v4/pkg/recorder"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/internaltest"
	"github.com/maruel/genai/internal/myrecorder"
	"github.com/maruel/genai/internal/realtime"
	"github.com/maruel/genai/internal/realtimetest"
	"github.com/maruel/genai/providers/gemini"
	"github.com/maruel/genai/scoreboard"
	"github.com/maruel/genai/smoke"
	"github.com/maruel/genai/smoke/smoketest"
	"github.com/maruel/genai/websocketrecord"
)

type speechTransport func(*http.Request) (*http.Response, error)

func (f speechTransport) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

type speechCloseBody struct {
	io.ReadCloser

	close func()
}

func (b *speechCloseBody) Close() error {
	b.close()
	return b.ReadCloser.Close()
}

// errSpeechSeek is the error of a [speechSeekOnce] seek after the first.
var errSpeechSeek = errors.New("seek failed")

// speechSeekOnce is a Source that fails every Seek after the first.
type speechSeekOnce struct {
	io.ReadSeeker

	seeks int
}

func (s *speechSeekOnce) Seek(offset int64, whence int) (int64, error) {
	s.seeks++
	if s.seeks > 1 {
		return 0, errSpeechSeek
	}
	return s.ReadSeeker.Seek(offset, whence)
}

const liveEndpoint = "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"

// liveInteractionsEndpoint serves the full-duplex models.
const liveInteractionsEndpoint = "wss://generativelanguage.googleapis.com/v1beta/interactions/live"

var thinkingModels = []string{
	"gemini-3.8-flash",
	"gemini-4-hydrogen",
	"gemini-4-neon",
	"gemini-flash-lite-latest",
}

func TestClient(t *testing.T) {
	t.Parallel()

	t.Run("ConnectLiveRaw", testClientConnectLiveRaw)
	t.Run("BackgroundTool", func(t *testing.T) {
		t.Parallel()
		key := internaltest.GetEnv("GEMINI_API_KEY")
		if key == "" {
			key = "<insert_api_key_here>"
		}
		c, err := gemini.New(t.Context(), genai.ProviderOptionAPIKey(key), genai.ProviderOptionModel("gemini-3.8-live"), genai.ProviderOptionModalities{genai.ModalityAudio})
		if err != nil {
			t.Fatal(err)
		}
		schema := genai.JSONSchema(`{"type":"object","properties":{}}`)
		// get_time stays BLOCKING beside the NON_BLOCKING async tool; the
		// recorded setup carries both behaviors.
		s, err := liveRecorder(t, c).ConnectRealtime(smoke.WithRealtimeSessionName(t.Context(), "background_tool"),
			genai.RealtimeOptionInstructions("Reply in English. When the user asks for the access code, call lookup_code and tell them it is on its way. Read the code once the result arrives."),
			&genai.RealtimeOptionAudio{OutputTranscription: true},
			&genai.RealtimeOptionTools{Tools: []genai.RealtimeTool{
				{Name: "get_time", Description: "Get the current time", InputSchemaOverride: schema},
				{Name: "lookup_code", Description: "Look up the current access code", InputSchemaOverride: schema, ReadOnly: true, Async: true},
			}})
		if err != nil {
			t.Fatal(err)
		}
		realtimetest.Close(t, s)
		got := internaltest.BackgroundToolTurn(t, s, "What is the access code? Call lookup_code, then tell me the code.", "lookup_code", `{"code":"violet seven"}`)
		if !strings.Contains(strings.ToLower(got), "violet") {
			t.Fatalf("reply %q does not contain the result", got)
		}
	})
	t.Run("ResumeBackgroundTool", func(t *testing.T) {
		t.Parallel()
		key := internaltest.GetEnv("GEMINI_API_KEY")
		if key == "" {
			key = "<insert_api_key_here>"
		}
		c, err := gemini.New(t.Context(), genai.ProviderOptionAPIKey(key), genai.ProviderOptionModel("gemini-3.8-live"), genai.ProviderOptionModalities{genai.ModalityAudio})
		if err != nil {
			t.Fatal(err)
		}
		r := liveRecorder(t, c)
		opts := []genai.RealtimeOption{
			genai.RealtimeOptionInstructions("Reply in English. When the user asks for the access code, call lookup_code and tell them it is on its way. Read the code once the result arrives."),
			&genai.RealtimeOptionAudio{OutputTranscription: true},
			&genai.RealtimeOptionTools{Tools: []genai.RealtimeTool{
				{Name: "lookup_code", Description: "Look up the current access code", InputSchemaOverride: genai.JSONSchema(`{"type":"object","properties":{}}`), ReadOnly: true, Async: true},
			}},
		}
		ctx, cancel := context.WithTimeout(t.Context(), 2*time.Minute)
		t.Cleanup(cancel)
		// The first connection issues the call and ends its turn without the result.
		s1, err := r.ConnectRealtime(smoke.WithRealtimeSessionName(ctx, "first"), append(opts, &gemini.RealtimeOption{SessionResumption: true})...)
		if err != nil {
			t.Fatal(err)
		}
		if err := s1.Send(ctx, genai.RealtimeInputContent{Text: "What is the access code? Call lookup_code, then tell me the code.", Generate: true}); err != nil {
			t.Fatal(err)
		}
		var call genai.ToolCall
		handle := ""
		for e, err := range s1.Receive(ctx) {
			if err != nil {
				t.Fatal(err)
			}
			switch e.Kind {
			case genai.RealtimeEventContentToolCalls:
				call = e.Content.ToolCalls[0]
			case genai.RealtimeEventProvider:
				if p, ok := e.ProviderEvent.(*gemini.Resumption); ok && p.Handle != "" {
					handle = p.Handle
				}
			case genai.RealtimeEventError:
				t.Fatal(e.Error)
			default:
			}
			if e.Kind == genai.RealtimeEventTurnDone && call.ID != "" && handle != "" {
				break
			}
		}
		if err := s1.Close(); err != nil {
			t.Fatal(err)
		}
		// The resumed connection accepts the result of the previous connection's call.
		resume := slices.Concat(opts, []genai.RealtimeOption{&gemini.RealtimeOption{ResumeHandle: handle, ResumeToolCalls: []genai.ToolCall{call}}})
		s2, err := r.ConnectRealtime(smoke.WithRealtimeSessionName(ctx, "resumed"), resume...)
		if ce, ok := errors.AsType[*realtime.CloseError](err); ok && ce.Code == 1008 && strings.Contains(ce.Reason, "already connected to an existing client") {
			// Observed live once: Gemini had not yet released s1's session when the
			// resume arrived, and a retry passed. The refusal keeps its fixture, so a
			// replay takes this path only when its recording did, without the wait.
			if _, replay := s1.(interface{ IsReplay() bool }); !replay {
				select {
				case <-ctx.Done():
					t.Fatal(ctx.Err())
				case <-time.After(2 * time.Second):
				}
			}
			s2, err = r.ConnectRealtime(smoke.WithRealtimeSessionName(ctx, "resumed"), resume...)
		}
		if err != nil {
			t.Fatal(err)
		}
		realtimetest.Close(t, s2)
		if err := s2.Send(ctx, genai.RealtimeInputContent{ToolResults: []genai.ToolCallResult{{ID: call.ID, Name: call.Name, Result: `{"code":"violet seven"}`}}}); err != nil {
			t.Fatal(err)
		}
		var got strings.Builder
		for e, err := range s2.Receive(ctx) {
			if err != nil {
				t.Fatal(err)
			}
			if e.Kind == genai.RealtimeEventTranscriptOutput && !e.Content.Final {
				got.WriteString(e.Content.Text)
			}
			if e.Kind == genai.RealtimeEventTurnDone && got.Len() != 0 {
				break
			}
		}
		if !strings.Contains(strings.ToLower(got.String()), "violet") {
			t.Fatalf("reply %q does not contain the result", got.String())
		}
	})
	t.Run("ResumeDuplexTool", func(t *testing.T) {
		t.Parallel()
		key := internaltest.GetEnv("GEMINI_API_KEY")
		if key == "" {
			key = "<insert_api_key_here>"
		}
		c, err := gemini.New(t.Context(), genai.ProviderOptionAPIKey(key), genai.ProviderOptionModel("gemini-live-duplex-1"))
		if err != nil {
			t.Fatal(err)
		}
		r := liveRecorder(t, c)
		opts := []genai.RealtimeOption{
			genai.RealtimeOptionInstructions("List of tools:"),
			&genai.RealtimeOptionTools{Tools: []genai.RealtimeTool{
				{Name: "lookup_code", Description: "Look up the current access code", InputSchemaOverride: genai.JSONSchema(`{"type":"object","properties":{}}`), ReadOnly: true, Async: true},
			}},
		}
		ctx, cancel := context.WithTimeout(t.Context(), 2*time.Minute)
		t.Cleanup(cancel)
		// The first connection hears the request, issues the call and detaches.
		s1, err := r.ConnectRealtime(smoke.WithRealtimeSessionName(ctx, "first"), append(opts, &gemini.RealtimeOption{SessionResumption: true})...)
		if err != nil {
			t.Fatal(err)
		}
		_, replay := s1.(interface{ IsReplay() bool })
		raw, err := scoreboard.TestdataFiles.ReadFile("testdata/speech/code-24000.flac")
		if err != nil {
			t.Fatal(err)
		}
		pcm, rate, err := smoke.DecodePCM16FLAC(raw)
		if err != nil {
			t.Fatal(err)
		}
		if pcm, err = smoke.ResamplePCM16(pcm, rate, s1.Info().InputFormat.SampleRate); err != nil {
			t.Fatal(err)
		}
		var sender sync.WaitGroup
		sender.Go(func() {
			// The model listens in real time, 100 ms per chunk; replay needs no pacing.
			var pace <-chan time.Time
			if !replay {
				tk := time.NewTicker(100 * time.Millisecond)
				defer tk.Stop()
				pace = tk.C
			}
			for chunk := range slices.Chunk(pcm, 3200) {
				if s1.Send(ctx, genai.RealtimeInputContent{Audio: chunk}) != nil {
					return
				}
				if pace != nil {
					<-pace
				}
			}
		})
		var call genai.ToolCall
		handle := ""
		for e, err := range s1.Receive(ctx) {
			if err != nil {
				t.Fatal(err)
			}
			if p, ok := e.ProviderEvent.(*gemini.Resumption); ok {
				handle = p.Handle
			}
			if e.Kind == genai.RealtimeEventContentToolCalls {
				call = e.Content.ToolCalls[0]
				break
			}
		}
		if err := s1.Close(); err != nil {
			t.Fatal(err)
		}
		sender.Wait()
		if handle != s1.Info().ID || call.Name != "lookup_code" {
			t.Fatalf("handle %q, call %+v", handle, call)
		}
		// The resumed connection answers the previous connection's call.
		s2, err := r.ConnectRealtime(smoke.WithRealtimeSessionName(ctx, "resumed"), slices.Concat(opts, []genai.RealtimeOption{&gemini.RealtimeOption{ResumeHandle: handle, ResumeToolCalls: []genai.ToolCall{call}}})...)
		if err != nil {
			t.Fatal(err)
		}
		if err := s2.Send(ctx, genai.RealtimeInputContent{ToolResults: []genai.ToolCallResult{{ID: call.ID, Name: call.Name, Result: `{"code":"violet seven"}`}}}); err != nil {
			t.Fatal(err)
		}
		var got strings.Builder
		for e, err := range s2.Receive(ctx) {
			if err != nil {
				t.Fatal(err)
			}
			if e.Kind == genai.RealtimeEventTranscriptOutput && !e.Content.Final {
				got.WriteString(e.Content.Text)
			}
			if e.Kind == genai.RealtimeEventTurnDone && got.Len() != 0 {
				break
			}
		}
		if !strings.Contains(strings.ToLower(got.String()), "violet") {
			t.Fatalf("reply %q does not contain the result", got.String())
		}
		li := s2
		if u, ok := s2.(interface{ Unwrap() genai.RealtimeSession }); ok {
			li = u.Unwrap()
		}
		lis, ok := li.(*gemini.LiveInteractionSession)
		if !ok {
			t.Fatalf("session %T", li)
		}
		if err := lis.Complete(ctx); err != nil {
			t.Fatal(err)
		}
		if err := s2.Close(); err != nil {
			t.Fatal(err)
		}
	})
	t.Run("ConnectRealtime", func(t *testing.T) {
		t.Parallel()

		t.Run("unsupported option type", func(t *testing.T) {
			t.Parallel()

			s, err := liveClient(t).ConnectRealtime(t.Context(), genai.GenOptionSeed(1))
			if _, ok := errors.AsType[*base.ErrNotSupported](err); s != nil || !ok {
				t.Fatalf("unsupported option: %+v, %v", s, err)
			}
		})
		t.Run("unsupported output rate", func(t *testing.T) {
			t.Parallel()

			s, err := liveClient(t).ConnectRealtime(t.Context(), &genai.RealtimeOptionAudio{OutputFormat: genai.AudioFormat{SampleRate: 16000}})
			if e, ok := errors.AsType[*base.ErrNotSupported](err); s != nil || !ok || !slices.Equal(e.Options, []string{"RealtimeOptionAudio.OutputFormat"}) {
				t.Fatalf("unsupported output rate: %+v, %v", s, err)
			}
		})
		t.Run("Conversation", func(t *testing.T) {
			t.Parallel()

			received := make(chan []map[string]any, 1)
			endpoint := livePeer(t, func(ctx context.Context, ws *websocket.Conn, setup map[string]any) {
				s, _ := setup["setup"].(map[string]any)
				if s["model"] != "models/gemini-3.8-live" {
					t.Errorf("model: %v", s)
				}
				g, _ := s["generationConfig"].(map[string]any)
				if !reflect.DeepEqual(g["responseModalities"], []any{"AUDIO"}) || !reflect.DeepEqual(g["speechConfig"], map[string]any{"languageCode": "fr-CA"}) || len(g) != 2 {
					t.Errorf("unexpected generation config: %v", g)
				}
				ri, _ := s["realtimeInputConfig"].(map[string]any)
				if ri["turnCoverage"] != "TURN_INCLUDES_ONLY_ACTIVITY" || ri["activityHandling"] != "START_OF_ACTIVITY_INTERRUPTS" {
					t.Errorf("input config: %v", ri)
				}
				trans, _ := s["inputAudioTranscription"].(map[string]any)
				if !reflect.DeepEqual(trans["languageCodes"], []any{"en-US"}) {
					t.Errorf("transcription: %v", trans)
				}
				if c := s["contextWindowCompression"]; !reflect.DeepEqual(c, map[string]any{"slidingWindow": map[string]any{}}) {
					t.Errorf("server-default compression: %v", c)
				}
				for _, key := range []string{"proactivity", "enableAffectiveDialog", "thinkingConfig"} {
					if _, ok := s[key]; ok {
						t.Errorf("unexpected %s", key)
					}
				}
				messages := make([]map[string]any, 4)
				for i := range messages {
					messages[i] = realtimetest.Read(t, ctx, ws)
				}
				received <- messages
				realtimetest.Write(t, ctx, ws, `{"serverContent":{"modelTurn":{"parts":[{"inlineData":{"mimeType":"audio/pcm;rate=24000","data":"AQACAA=="}},{"text":"answer"},{"text":"weighing","thought":true}]},"interimInputTranscription":{"text":"hel"},"inputTranscription":{"text":"hello "},"outputTranscription":{"text":"good "},"generationComplete":true}}`)
				realtimetest.Write(t, ctx, ws, `{"serverContent":{"inputTranscription":{"text":"world","finished":true},"outputTranscription":{"text":"day","finished":true},"turnComplete":true},"usageMetadata":{"promptTokenCount":3,"responseTokenCount":5,"totalTokenCount":8},"goAway":{"timeLeft":"30s"},"sessionResumptionUpdate":{"newHandle":"resume","resumable":true}}`)
				for _, frame := range []string{
					`{"usageMetadata":{"promptTokenCount":1,"totalTokenCount":1}}`,
					`{"serverContent":{"outputTranscription":{"text":"early","finished":true}}}`,
					`{"serverContent":{"modelTurn":{"parts":[{"text":"first"}]}}}`,
					`{"serverContent":{"modelTurn":{"parts":[{"text":" chunk"}]}},"usageMetadata":{"promptTokenCount":2,"totalTokenCount":2}}`,
					`{"serverContent":{"generationComplete":true}}`,
					`{"serverContent":{"turnComplete":true},"usageMetadata":{"promptTokenCount":3,"totalTokenCount":3}}`,
					`{"serverContent":{"outputTranscription":{"text":"late","finished":true}}}`,
					`{"usageMetadata":{"promptTokenCount":4,"totalTokenCount":4}}`,
					`{"serverContent":{"modelTurn":{"parts":[{"text":"second"}]}}}`,
					`{"usageMetadata":{"promptTokenCount":5,"totalTokenCount":5}}`,
					`{"serverContent":{"interrupted":true}}`,
					`{"serverContent":{"turnComplete":true},"usageMetadata":{"promptTokenCount":6,"totalTokenCount":6}}`,
					`{"toolCall":{"functionCalls":[{"id":"call","name":"lookup","args":{}}]}}`,
				} {
					realtimetest.Write(t, ctx, ws, frame)
				}
				result := realtimetest.Read(t, ctx, ws)
				if result["toolResponse"] == nil {
					t.Errorf("tool result: %v", result)
				}
				for _, frame := range []string{
					`{"serverContent":{"modelTurn":{"parts":[{"text":"tool continuation"}]},"generationComplete":true}}`,
					`{"serverContent":{"turnComplete":true},"usageMetadata":{"promptTokenCount":7,"totalTokenCount":7}}`,
					`{"serverContent":{"turnComplete":true},"usageMetadata":{"promptTokenCount":8,"totalTokenCount":8}}`,
					`{"serverContent":{"modelTurn":{"parts":[{"text":"third"}]},"turnComplete":true},"usageMetadata":{"promptTokenCount":9,"totalTokenCount":9}}`,
				} {
					realtimetest.Write(t, ctx, ws, frame)
				}
				_, _, _ = ws.Read(ctx)
			})
			s, err := liveClient(t).ConnectRealtime(t.Context(), &genai.RealtimeOptionAudio{InputFormat: genai.AudioFormat{SampleRate: 48000}, InputLanguage: "en-US", InputTranscription: true, OutputLanguage: "fr-CA", OutputTranscription: true}, &gemini.RealtimeOption{Endpoint: endpoint, SessionResumption: true}, &genai.RealtimeOptionTools{Tools: []genai.RealtimeTool{{Name: "lookup", Description: "lookup", InputSchemaOverride: jsontext.Value(`{"type":"object"}`)}}})
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = s.Close() })
			info := s.Info()
			if info.ID != "live-test" || info.InputFormat != (genai.AudioFormat{SampleRate: 48000}) || info.OutputFormat != (genai.AudioFormat{SampleRate: 24000}) || info.TurnDetection != genai.RealtimeTurnServer || info.Capabilities.CancelResponse || !slices.Contains(info.InputModalities, genai.ModalityImage) {
				t.Fatalf("info: %+v", info)
			}
			inputs := []genai.RealtimeInput{genai.RealtimeInputContent{Text: "context"}, genai.RealtimeInputContent{Text: "question", Generate: true}, genai.RealtimeInputContent{Audio: []byte{1, 0}}, genai.RealtimeInputContent{Commit: true}}
			for i := range inputs {
				if err := s.Send(t.Context(), inputs[i]); err != nil {
					t.Fatal(err)
				}
			}
			messages := <-received
			passive := internaltest.AssertType[map[string]any](t, messages[0]["clientContent"])
			if passive["turnComplete"] != false || internaltest.AssertType[map[string]any](t, internaltest.AssertType[[]any](t, passive["turns"])[0])["role"] != "user" {
				t.Fatalf("passive context: %v", messages[0])
			}
			cc := internaltest.AssertType[map[string]any](t, messages[1]["clientContent"])
			if cc["turnComplete"] != true {
				t.Errorf("text did not complete turn: %v", cc)
			}
			turns := internaltest.AssertType[[]any](t, cc["turns"])
			if internaltest.AssertType[map[string]any](t, turns[0])["role"] != "user" {
				t.Errorf("text changed role: %v", cc)
			}
			if internaltest.AssertType[map[string]any](t, internaltest.AssertType[map[string]any](t, messages[2]["realtimeInput"])["audio"])["mimeType"] != "audio/pcm;rate=48000" {
				t.Errorf("audio: %v", messages[2])
			}
			if internaltest.AssertType[map[string]any](t, messages[3]["realtimeInput"])["audioStreamEnd"] != true {
				t.Errorf("stream end: %v", messages[3])
			}
			want := []genai.RealtimeEventKind{genai.RealtimeEventContentAudio, genai.RealtimeEventContentText, genai.RealtimeEventContentReasoning, genai.RealtimeEventTranscriptInputInterim, genai.RealtimeEventTranscriptInput, genai.RealtimeEventTranscriptOutput, genai.RealtimeEventGenerationDone, genai.RealtimeEventTranscriptInput, genai.RealtimeEventTranscriptOutput, genai.RealtimeEventTurnDone, genai.RealtimeEventUsage, genai.RealtimeEventProvider, genai.RealtimeEventProvider}
			responseID := ""
			for i, kind := range want {
				e := realtimetest.Receive(t, s, kind)
				if i == 0 {
					responseID = e.ResponseID
					if responseID == "" {
						t.Fatal("model output has no response identity")
					}
				}
				id := responseID
				if kind == genai.RealtimeEventTranscriptInput || kind == genai.RealtimeEventTranscriptInputInterim || kind == genai.RealtimeEventProvider {
					id = ""
				}
				if e.ResponseID != id || e.ItemID != "" {
					t.Fatalf("event %d: %+v", i, e)
				}
				switch i {
				case 0:
					if !reflect.DeepEqual(e.Content.Audio, []byte{1, 0, 2, 0}) {
						t.Errorf("audio: %v", e.Content.Audio)
					}
				case 2:
					if e.Content.Reasoning != "weighing" || e.Content.Text != "" {
						t.Errorf("reasoning: %+v", e.Content)
					}
				case 3:
					if e.Content.Final || e.Content.Text != "hel" {
						t.Errorf("interim transcript: %+v", e)
					}
				case 7:
					if !e.Content.Final || e.Content.Text != "hello world" {
						t.Errorf("final transcript: %+v", e)
					}
				case 8:
					if !e.Content.Final || e.Content.Text != "good day" {
						t.Errorf("final transcript: %+v", e)
					}
				case 10:
					if e.Usage.TotalTokens != 8 {
						t.Errorf("usage: %+v", e)
					}
				case 11:
					if p, ok := e.ProviderEvent.(*gemini.GoAway); !ok || p.TimeLeft != 30*time.Second {
						t.Errorf("goaway: %+v", e)
					}
				case 12:
					if p, ok := e.ProviderEvent.(*gemini.Resumption); !ok || p.Handle != "resume" {
						t.Errorf("resumption: %+v", e)
					}
				}
			}
			ids := map[string]string{"": "", "initial": responseID}
			for i, want := range []struct {
				kind  genai.RealtimeEventKind
				group string
				total int64
			}{
				{genai.RealtimeEventUsage, "", 1},
				{genai.RealtimeEventTranscriptOutput, "", 0},
				{genai.RealtimeEventContentText, "first", 0},
				{genai.RealtimeEventContentText, "first", 0},
				{genai.RealtimeEventUsage, "", 2},
				{genai.RealtimeEventGenerationDone, "first", 0},
				{genai.RealtimeEventTurnDone, "first", 0},
				{genai.RealtimeEventUsage, "first", 3},
				{genai.RealtimeEventTranscriptOutput, "", 0},
				{genai.RealtimeEventUsage, "", 4},
				{genai.RealtimeEventContentText, "second", 0},
				{genai.RealtimeEventUsage, "", 5},
				{genai.RealtimeEventInterrupted, "second", 0},
				{genai.RealtimeEventGenerationDone, "second", 0},
				{genai.RealtimeEventTurnDone, "second", 0},
				{genai.RealtimeEventUsage, "second", 6},
				{genai.RealtimeEventContentToolCalls, "tool", 0},
				{genai.RealtimeEventContentText, "tool", 0},
				{genai.RealtimeEventGenerationDone, "tool", 0},
				{genai.RealtimeEventTurnDone, "tool", 0},
				{genai.RealtimeEventUsage, "", 7},
				{genai.RealtimeEventTurnDone, "", 0},
				{genai.RealtimeEventUsage, "", 8},
				{genai.RealtimeEventContentText, "third", 0},
				{genai.RealtimeEventTurnDone, "third", 0},
				{genai.RealtimeEventUsage, "third", 9},
			} {
				e := realtimetest.Receive(t, s, want.kind)
				if _, exists := ids[want.group]; !exists {
					if e.ResponseID == "" {
						t.Fatalf("event %d: missing response identity", i)
					}
					for group, id := range ids {
						if id == e.ResponseID {
							t.Fatalf("event %d: response %q reused identity of %q", i, want.group, group)
						}
					}
					ids[want.group] = e.ResponseID
				}
				if e.ResponseID != ids[want.group] {
					t.Fatalf("event %d: identity %q, want %q", i, e.ResponseID, ids[want.group])
				}
				if want.kind == genai.RealtimeEventUsage && e.Usage.TotalTokens != want.total {
					t.Fatalf("event %d: usage %+v", i, e.Usage)
				}
				if e.Kind == genai.RealtimeEventContentToolCalls {
					if err := s.Send(t.Context(), genai.RealtimeInputContent{ToolResults: []genai.ToolCallResult{{ID: "call", Name: "lookup", Result: "ok"}}}); err != nil {
						t.Fatal(err)
					}
				}
			}
		})

		t.Run("IncludeReasoningDefaultLevel", func(t *testing.T) {
			t.Parallel()

			endpoint := livePeer(t, func(ctx context.Context, ws *websocket.Conn, setup map[string]any) {
				s, _ := setup["setup"].(map[string]any)
				g, _ := s["generationConfig"].(map[string]any)
				c, ok := g["thinkingConfig"].(map[string]any)
				if !ok || c["thinkingLevel"] != "low" || c["includeThoughts"] != true {
					t.Errorf("thinking config: %v", g)
				}
			})
			s, err := liveClientForModel(t, "gemini-3.8-live-extended-thinking").ConnectRealtime(t.Context(), &gemini.RealtimeOption{Endpoint: endpoint}, genai.IncludeReasoning)
			if err != nil {
				t.Fatal(err)
			}
			realtimetest.Close(t, s)
		})
		t.Run("ThinkingLevel", func(t *testing.T) {
			t.Parallel()

			endpoint := livePeer(t, func(ctx context.Context, ws *websocket.Conn, setup map[string]any) {
				s, _ := setup["setup"].(map[string]any)
				g, _ := s["generationConfig"].(map[string]any)
				if c, ok := g["thinkingConfig"].(map[string]any); !ok || c["thinkingLevel"] != "high" || len(g) != 2 {
					t.Errorf("generation config: %v", g)
				}
			})
			s, err := liveClientForModel(t, "gemini-3.8-live-extended-thinking").ConnectRealtime(t.Context(), &gemini.RealtimeOption{Endpoint: endpoint}, genai.EffortHigh)
			if err != nil {
				t.Fatal(err)
			}
			realtimetest.Close(t, s)
		})
		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			t.Run("InteractionStatus", func(t *testing.T) {
				t.Parallel()

				endpoint := livePeer(t, func(ctx context.Context, ws *websocket.Conn, setup map[string]any) {
					s, _ := setup["setup"].(map[string]any)
					g, _ := s["generationConfig"].(map[string]any)
					if c, ok := g["thinkingConfig"].(map[string]any); !ok || c["thinkingLevel"] != "low" {
						t.Errorf("default thinking config: %v", g)
					}
					if got := firstDeclaration(setup)["behavior"]; got != "NON_BLOCKING" {
						t.Errorf("behavior=%v", got)
					}
					realtimetest.Write(t, ctx, ws, `{"serverContent":{"generationComplete":true,"turnComplete":true,"interactionStatus":"IN_PROGRESS"}}`)
					realtimetest.Write(t, ctx, ws, `{"toolCall":{"functionCalls":[{"id":"call","name":"lookup","args":{}}]}}`)
					if _, ok := realtimetest.Read(t, ctx, ws)["toolResponse"]; !ok {
						t.Error("missing tool response")
					}
					realtimetest.Write(t, ctx, ws, `{"serverContent":{"generationComplete":true,"turnComplete":true,"interactionStatus":"IDLE"}}`)
				})
				s, err := liveClientForModel(t, "gemini-3.8-live-extended-thinking").ConnectRealtime(t.Context(), &gemini.RealtimeOption{Endpoint: endpoint}, &genai.RealtimeOptionTools{Tools: []genai.RealtimeTool{{Name: "lookup", Description: "lookup", InputSchemaOverride: jsontext.Value(`{"type":"object"}`)}}})
				if err != nil {
					t.Fatal(err)
				}
				realtimetest.Close(t, s)
				next, stop := iter.Pull2(s.Receive(t.Context()))
				t.Cleanup(stop)
				e, err, ok := next()
				if !ok || err != nil {
					t.Fatalf("event=%+v err=%v ok=%v", e, err, ok)
				}
				if p, ok := e.ProviderEvent.(*gemini.InteractionStatus); !ok || p.Status != gemini.InteractionStatusInProgress || e.Kind != genai.RealtimeEventProvider {
					t.Fatalf("first event=%+v", e)
				}
				if e, err, ok = next(); !ok || err != nil || e.Kind != genai.RealtimeEventGenerationDone {
					t.Fatalf("generation event=%+v err=%v ok=%v", e, err, ok)
				}
				if e, err, ok = next(); !ok || err != nil || e.Kind != genai.RealtimeEventContentToolCalls || len(e.Content.ToolCalls) != 1 {
					t.Fatalf("tool event=%+v err=%v ok=%v", e, err, ok)
				}
				if err := s.Send(t.Context(), genai.RealtimeInputContent{ToolResults: []genai.ToolCallResult{{ID: "call", Name: "lookup", Result: "ok"}}}); err != nil {
					t.Fatal(err)
				}
				if e, err, ok = next(); !ok || err != nil {
					t.Fatalf("event=%+v err=%v ok=%v", e, err, ok)
				}
				if p, ok := e.ProviderEvent.(*gemini.InteractionStatus); !ok || p.Status != gemini.InteractionStatusIdle || e.Kind != genai.RealtimeEventProvider {
					t.Fatalf("idle event=%+v", e)
				}
				if e, err, ok = next(); !ok || err != nil || e.Kind != genai.RealtimeEventGenerationDone {
					t.Fatalf("answer generation event=%+v err=%v ok=%v", e, err, ok)
				}
				if e, err, ok = next(); !ok || err != nil || e.Kind != genai.RealtimeEventTurnDone {
					t.Fatalf("turn event=%+v err=%v ok=%v", e, err, ok)
				}
			})
		})

		t.Run("ToolCorrelation", func(t *testing.T) {
			t.Parallel()

			result := make(chan map[string]any, 1)
			endpoint := livePeer(t, func(ctx context.Context, ws *websocket.Conn, setup map[string]any) {
				if firstDeclaration(setup)["behavior"] != "BLOCKING" {
					t.Error("tools must block")
				}
				realtimetest.Write(t, ctx, ws, `{"toolCall":{"functionCalls":[{"name":"lookup","args":{"q":"a"}},{"id":"provided","name":"lookup","args":{}}]}}`)
				result <- realtimetest.Read(t, ctx, ws)
				realtimetest.Write(t, ctx, ws, `{"toolCall":{"functionCalls":[{"id":"cancel-me","name":"lookup","args":{}},{"id":"still-pending","name":"lookup","args":{}}]},"toolCallCancellation":{"ids":["cancel-me"]}}`)
				result <- realtimetest.Read(t, ctx, ws)
				_, _, _ = ws.Read(ctx)
			})
			cfg := []genai.RealtimeOption{&genai.RealtimeOptionTools{Tools: []genai.RealtimeTool{{Name: "lookup", Description: "lookup", InputSchemaOverride: jsontext.Value(`{"type":"object"}`)}}}}
			s, err := liveClient(t).ConnectRealtime(t.Context(), append([]genai.RealtimeOption{&gemini.RealtimeOption{Endpoint: endpoint}}, cfg...)...)
			if err != nil {
				t.Fatal(err)
			}
			closed := false
			t.Cleanup(func() {
				if !closed {
					if err := s.Close(); err != nil {
						t.Error(err)
					}
				}
			})
			e := realtimetest.Receive(t, s, genai.RealtimeEventContentToolCalls)
			if len(e.Content.ToolCalls) != 2 || e.Content.ToolCalls[0].ID == "" || e.Content.ToolCalls[0].ID == e.Content.ToolCalls[1].ID {
				t.Fatalf("calls: %+v", e)
			}
			bad := genai.RealtimeInputContent{ToolResults: []genai.ToolCallResult{{ID: e.Content.ToolCalls[0].ID, Name: "lookup", Result: "ok"}, {ID: "unknown", Name: "lookup", Result: "ok"}}}
			if err := s.Send(t.Context(), bad); err == nil {
				t.Fatal("accepted unmatched result batch")
			}
			good := genai.RealtimeInputContent{ToolResults: []genai.ToolCallResult{{ID: e.Content.ToolCalls[0].ID, Name: "lookup", Result: "ok"}, {ID: "provided", Name: "lookup", Result: `{"found":true}`}}}
			if err := s.Send(t.Context(), good); err != nil {
				t.Fatal(err)
			}
			responses := internaltest.AssertType[[]any](t, internaltest.AssertType[map[string]any](t, (<-result)["toolResponse"])["functionResponses"])
			first := internaltest.AssertType[map[string]any](t, responses[0])
			if _, ok := first["id"]; ok {
				t.Error("synthetic ID leaked to provider")
			}
			if internaltest.AssertType[map[string]any](t, first["response"])["response"] != "ok" || internaltest.AssertType[map[string]any](t, responses[1])["id"] != "provided" {
				t.Errorf("results: %v", responses)
			}
			if err := s.Send(t.Context(), good); err == nil {
				t.Fatal("accepted duplicate results")
			}
			call := realtimetest.Receive(t, s, genai.RealtimeEventContentToolCalls)
			// Translation has already cancelled the call, while the cancellation
			// event remains queued. This deterministically exercises the host race.
			late := genai.ToolCallResult{ID: "cancel-me", Name: "lookup", Result: "late"}
			valid := genai.ToolCallResult{ID: "still-pending", Name: "lookup", Result: "ok"}
			for _, batch := range [][]genai.ToolCallResult{{late}, {valid, late}, {late, valid}} {
				err := s.Send(t.Context(), genai.RealtimeInputContent{ToolResults: batch})
				cancelErr, ok := errors.AsType[*genai.RealtimeToolCallCancelledError](err)
				if !ok || !reflect.DeepEqual(cancelErr.ToolCallIDs, []string{"cancel-me"}) {
					t.Fatalf("cancelled batch error = %v", err)
				}
			}
			for _, bad := range []genai.ToolCallResult{{ID: "unknown", Name: "lookup", Result: "ok"}, {ID: "cancel-me", Name: "wrong", Result: "ok"}} {
				for _, batch := range [][]genai.ToolCallResult{{bad}, {late, bad}, {bad, late}} {
					err := s.Send(t.Context(), genai.RealtimeInputContent{ToolResults: batch})
					if _, ok := errors.AsType[*genai.RealtimeToolCallCancelledError](err); err == nil || ok {
						t.Fatalf("unmatched batch error = %v", err)
					}
				}
			}
			if err := s.Send(t.Context(), genai.RealtimeInputContent{ToolResults: []genai.ToolCallResult{valid}}); err != nil {
				t.Fatal(err)
			}
			remaining := internaltest.AssertType[[]any](t, internaltest.AssertType[map[string]any](t, (<-result)["toolResponse"])["functionResponses"])
			if len(remaining) != 1 || internaltest.AssertType[map[string]any](t, remaining[0])["id"] != "still-pending" {
				t.Fatalf("rejected batch mutated wire or correlation: %+v", remaining)
			}
			cancelled := realtimetest.Receive(t, s, genai.RealtimeEventToolCallsCancelled)
			if !reflect.DeepEqual(cancelled.Content.ToolCallIDs, []string{"cancel-me"}) {
				t.Fatalf("cancellation: %+v %+v", call, cancelled)
			}
			err = s.Send(t.Context(), genai.RealtimeInputContent{ToolResults: []genai.ToolCallResult{late}})
			cancelErr, ok := errors.AsType[*genai.RealtimeToolCallCancelledError](err)
			if !ok || !reflect.DeepEqual(cancelErr.ToolCallIDs, []string{"cancel-me"}) {
				t.Fatalf("late cancelled result: %v", err)
			}
			err = s.Close()
			closed = true
			if err != nil {
				t.Fatal(err)
			}
			if err := s.Send(t.Context(), genai.RealtimeInputContent{ToolResults: []genai.ToolCallResult{late}}); err == nil {
				t.Fatalf("closed transport misclassified as cancellation: %v", err)
			} else if _, ok := errors.AsType[*genai.RealtimeToolCallCancelledError](err); ok {
				t.Fatalf("closed transport misclassified as cancellation: %v", err)
			}
		})
		t.Run("CancellationAfterResult", func(t *testing.T) {
			t.Parallel()

			for _, reusedID := range []string{"answered", "unknown"} {
				t.Run(reusedID, func(t *testing.T) {
					t.Parallel()

					endpoint := livePeer(t, func(ctx context.Context, ws *websocket.Conn, _ map[string]any) {
						realtimetest.Write(t, ctx, ws, `{"toolCall":{"functionCalls":[{"id":"answered","name":"lookup","args":{}}]}}`)
						if _, ok := realtimetest.Read(t, ctx, ws)["toolResponse"]; !ok {
							t.Error("missing valid result")
						}
						realtimetest.Write(t, ctx, ws, `{"toolCallCancellation":{"ids":["answered","unknown"]}}`)
						if _, ok := realtimetest.Read(t, ctx, ws)["clientContent"]; !ok {
							t.Error("unmatched cancelled result wrote to wire")
						}
						realtimetest.Write(t, ctx, ws, `{"toolCall":{"functionCalls":[{"id":"`+reusedID+`","name":"lookup","args":{}}]}}`)
						_, _, _ = ws.Read(ctx)
					})
					s, err := liveClient(t).ConnectRealtime(t.Context(), &genai.RealtimeOptionTools{Tools: []genai.RealtimeTool{{Name: "lookup", Description: "lookup", InputSchemaOverride: jsontext.Value(`{"type":"object"}`)}}}, &gemini.RealtimeOption{Endpoint: endpoint})
					if err != nil {
						t.Fatal(err)
					}
					t.Cleanup(func() {
						if err := s.Close(); err != nil {
							t.Error(err)
						}
					})
					realtimetest.Receive(t, s, genai.RealtimeEventContentToolCalls)
					if err := s.Send(t.Context(), genai.RealtimeInputContent{ToolResults: []genai.ToolCallResult{{ID: "answered", Name: "lookup", Result: "ok"}}}); err != nil {
						t.Fatal(err)
					}
					realtimetest.Receive(t, s, genai.RealtimeEventToolCallsCancelled)
					for _, id := range []string{"answered", "unknown"} {
						err := s.Send(t.Context(), genai.RealtimeInputContent{ToolResults: []genai.ToolCallResult{{ID: id, Name: "lookup", Result: "late"}}})
						if _, ok := errors.AsType[*genai.RealtimeToolCallCancelledError](err); err == nil || ok {
							t.Fatalf("unknown cancellation provenance misclassified: %v", err)
						}
					}
					if err := s.Send(t.Context(), genai.RealtimeInputContent{Text: "continue"}); err != nil {
						t.Fatal(err)
					}
					next, stop := iter.Pull2(s.Receive(t.Context()))
					e, err, ok := next()
					stop()
					if !ok {
						t.Fatal("realtime session ended")
					}
					if err == nil || e.Kind == genai.RealtimeEventContentToolCalls {
						t.Fatalf("cancelled ID reuse admitted: %+v, %v", e, err)
					}
				})
			}
		})
		t.Run("CancelledToolHistory", func(t *testing.T) {
			t.Parallel()

			for _, failure := range []string{"reused ID", "entry limit", "metadata limit"} {
				t.Run(failure, func(t *testing.T) {
					t.Parallel()

					endpoint := livePeer(t, func(ctx context.Context, ws *websocket.Conn, _ map[string]any) {
						count := 1
						if failure == "entry limit" {
							count = 1024
						}
						calls := make([]map[string]any, count)
						ids := make([]string, count)
						for i := range calls {
							ids[i] = "cancel-" + strconv.Itoa(i)
							if failure == "metadata limit" {
								ids[i] = strings.Repeat("a", 64*1024-len("lookup"))
							}
							calls[i] = map[string]any{"id": ids[i], "name": "lookup", "args": map[string]any{}}
						}
						data, err := json.Marshal(map[string]any{"toolCall": map[string]any{"functionCalls": calls}, "toolCallCancellation": map[string]any{"ids": ids}})
						if err != nil {
							t.Error(err)
							return
						}
						realtimetest.Write(t, ctx, ws, string(data))
						if failure == "reused ID" {
							realtimetest.Write(t, ctx, ws, `{"toolCall":{"functionCalls":[{"id":"cancel-0","name":"lookup","args":{}}]}}`)
						} else {
							realtimetest.Write(t, ctx, ws, `{"toolCall":{"functionCalls":[{"id":"overflow","name":"lookup","args":{}}]},"toolCallCancellation":{"ids":["overflow"]}}`)
						}
						_, _, _ = ws.Read(ctx)
					})
					s, err := liveClient(t).ConnectRealtime(t.Context(), &gemini.RealtimeOption{Endpoint: endpoint})
					if err != nil {
						t.Fatal(err)
					}
					t.Cleanup(func() {
						if err := s.Close(); err != nil {
							t.Error(err)
						}
					})
					realtimetest.Receive(t, s, genai.RealtimeEventContentToolCalls)
					realtimetest.Receive(t, s, genai.RealtimeEventToolCallsCancelled)
					next, stop := iter.Pull2(s.Receive(t.Context()))
					event, err, ok := next()
					stop()
					if !ok {
						t.Fatal("realtime session ended")
					}
					_, cancelled := errors.AsType[*genai.RealtimeToolCallCancelledError](err)
					if err == nil || cancelled || event.Kind == genai.RealtimeEventContentToolCalls {
						t.Fatalf("ambiguous history admitted: %+v, %v", event, err)
					}
				})
			}
		})
		t.Run("ManualActivity", func(t *testing.T) {
			t.Parallel()

			got := make(chan []map[string]any, 1)
			endpoint := livePeer(t, func(ctx context.Context, ws *websocket.Conn, setup map[string]any) {
				s, _ := setup["setup"].(map[string]any)
				ri, _ := s["realtimeInputConfig"].(map[string]any)
				if aad, _ := ri["automaticActivityDetection"].(map[string]any); aad["disabled"] != true {
					t.Error("manual VAD not disabled")
				}
				msgs := make([]map[string]any, 3)
				for i := range msgs {
					msgs[i] = realtimetest.Read(t, ctx, ws)
				}
				got <- msgs
				realtimetest.Write(t, ctx, ws, `{"voiceActivity":{"type":"ACTIVITY_START"}}`)
				realtimetest.Write(t, ctx, ws, `{"serverContent":{"turnComplete":true}}`)
				_, _, _ = ws.Read(ctx)
			})
			s, err := liveClient(t).ConnectRealtime(t.Context(), genai.RealtimeTurnManual, &gemini.RealtimeOption{Endpoint: endpoint})
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = s.Close() })
			if err := s.Send(t.Context(), genai.RealtimeInputContent{Audio: []byte{0, 0}, Generate: true}); err != nil {
				t.Fatal(err)
			}
			for _, in := range []genai.RealtimeInput{genai.RealtimeTruncate{ItemID: "item_1"}, genai.RealtimeCancel{}, genai.RealtimeInputContent{Doc: genai.Doc{URL: "https://example.com/image.jpg"}, Generate: true}} {
				err := s.Send(t.Context(), in)
				if _, ok := errors.AsType[*base.ErrNotSupported](err); !ok {
					t.Errorf("%T: %v", in, err)
				}
			}
			if err := s.Send(t.Context(), genai.RealtimeInputContent{Generate: true}); err != nil {
				t.Fatalf("empty text generation: %v", err)
			}
			msgs := <-got
			if _, ok := internaltest.AssertType[map[string]any](t, msgs[0]["realtimeInput"])["activityStart"]; !ok {
				t.Errorf("activity start: %v", msgs)
			}
			if _, ok := internaltest.AssertType[map[string]any](t, msgs[1]["realtimeInput"])["audio"]; !ok {
				t.Errorf("audio: %v", msgs)
			}
			if _, ok := internaltest.AssertType[map[string]any](t, msgs[2]["realtimeInput"])["activityEnd"]; !ok {
				t.Errorf("activity end: %v", msgs)
			}
			realtimetest.Receive(t, s, genai.RealtimeEventTurnDone)
		})
		t.Run("TerminalProtocolErrors", func(t *testing.T) {
			t.Parallel()

			for _, frame := range []string{`{`, `{"serverContent":{"modelTurn":{"parts":[{"inlineData":{"mimeType":"audio/pcm;rate=16000","data":"AAAA"}}]}}}`, `{"serverContent":{"modelTurn":{"parts":[{"inlineData":{"mimeType":"audio/pcm;rate=24000","data":"AA=="}}]}}}`, `{"toolCall":{"functionCalls":[{"name":"bad","args":[]}]}}`, `{"toolCall":{"functionCalls":[{"id":"same","name":"a"},{"id":"same","name":"b"}]}}`, `{"goAway":{"timeLeft":"bad"}}`, `{"error":{"code":400,"message":"request is malformed"}}`} {
				t.Run(frame, func(t *testing.T) {
					t.Parallel()

					endpoint := livePeer(t, func(ctx context.Context, ws *websocket.Conn, _ map[string]any) {
						realtimetest.Write(t, ctx, ws, frame)
						_, _, _ = ws.Read(ctx)
					})
					s, err := liveClient(t).ConnectRealtime(t.Context(), &gemini.RealtimeOption{Endpoint: endpoint})
					if err != nil {
						t.Fatal(err)
					}
					t.Cleanup(func() { _ = s.Close() })
					next1, stop1 := iter.Pull2(s.Receive(t.Context()))
					_, first, ok := next1()
					stop1()
					if !ok {
						t.Fatal("realtime session ended")
					}
					if first == nil || (strings.Contains(frame, `"error"`) && !strings.Contains(first.Error(), "request is malformed")) {
						t.Fatalf("protocol error: %v", first)
					}
					next2, stop2 := iter.Pull2(s.Receive(t.Context()))
					_, second, ok := next2()
					stop2()
					if !ok {
						t.Fatal("realtime session ended")
					}
					if !errors.Is(second, first) {
						t.Fatalf("terminal cause changed: %v / %v", first, second)
					}
				})
			}
		})
		t.Run("Lifetime", func(t *testing.T) {
			t.Parallel()

			for _, mode := range []string{"close", "lifetime", "receive"} {
				t.Run(mode, func(t *testing.T) {
					t.Parallel()

					endpoint := livePeer(t, func(ctx context.Context, ws *websocket.Conn, _ map[string]any) { _, _, _ = ws.Read(ctx) })
					life, cancel := context.WithCancel(t.Context())
					t.Cleanup(cancel)
					s, err := liveClient(t).ConnectRealtime(life, &gemini.RealtimeOption{Endpoint: endpoint})
					if err != nil {
						t.Fatal(err)
					}
					if mode != "close" {
						t.Cleanup(func() { _ = s.Close() })
					}
					recv, stop := context.WithCancel(t.Context())
					t.Cleanup(stop)
					done := make(chan error, 1)
					go func() {
						next, stop := iter.Pull2(s.Receive(recv))
						_, err, _ := next()
						stop()
						done <- err
					}()
					want := context.Canceled
					switch mode {
					case "close":
						want = io.EOF
						_ = s.Close()
					case "lifetime":
						cancel()
					case "receive":
						stop()
					}
					select {
					case err := <-done:
						if !errors.Is(err, want) {
							t.Errorf("receive: %v", err)
						}
					case <-time.After(3 * time.Second):
						t.Fatal("Receive did not wake")
					}
					if err := s.Send(t.Context(), genai.RealtimeInputContent{Text: "late"}); !errors.Is(err, want) {
						t.Errorf("send after termination: %v", err)
					}
				})
			}
		})
		t.Run("Transcription", func(t *testing.T) {
			t.Parallel()

			// The recorded smoke probe covers the exchange; this covers what the
			// service never sends or the probe never tries.
			endpoint := livePeer(t, func(ctx context.Context, ws *websocket.Conn, _ map[string]any) {
				for _, frame := range []string{
					`{"serverContent":{"inputTranscription":{"text":"Bonjour"}}}`,
					`{"serverContent":{"modelTurn":{"parts":[{"text":"ignored"}]}}}`,
					`{"serverContent":{"generationComplete":true}}`,
				} {
					realtimetest.Write(t, ctx, ws, frame)
				}
				_, _, _ = ws.Read(ctx)
			})
			s, err := liveClientForModel(t, "gemini-3.5-transcribe-live").ConnectRealtime(t.Context(), genai.RealtimeOptionTranscription{}, &gemini.RealtimeOption{Endpoint: endpoint})
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = s.Close() })
			for _, in := range []genai.RealtimeInput{genai.RealtimeInputContent{Text: "hi", Generate: true}, genai.RealtimeInputContent{Audio: []byte{0, 0}, Generate: true}, genai.RealtimeCancel{}} {
				if _, ok := errors.AsType[*base.ErrNotSupported](s.Send(t.Context(), in)); !ok {
					t.Errorf("%+v accepted", in)
				}
			}
			var events []genai.RealtimeEvent
			for e, err := range s.Receive(t.Context()) {
				if err != nil {
					t.Fatal(err)
				}
				events = append(events, e)
				if e.Kind == genai.RealtimeEventTurnDone {
					break
				}
			}
			want := []genai.RealtimeEvent{
				{Kind: genai.RealtimeEventTranscriptInput, Content: genai.RealtimeContent{Text: "Bonjour"}},
				{Kind: genai.RealtimeEventTranscriptInput, Content: genai.RealtimeContent{Text: "Bonjour", Final: true}},
				{Kind: genai.RealtimeEventTurnDone},
			}
			if !reflect.DeepEqual(events, want) {
				t.Errorf("events:\n got %+v\nwant %+v", events, want)
			}
		})
		t.Run("OptionValidation", func(t *testing.T) {
			t.Parallel()

			c := liveClient(t)
			if _, err := c.ConnectRealtime(t.Context(), &gemini.RealtimeOption{}, &gemini.RealtimeOption{}); err == nil || !strings.Contains(err.Error(), "duplicate realtime option type") {
				t.Fatalf("duplicate option validation: %v", err)
			}
			for _, cfg := range [][]genai.RealtimeOption{{nil}, {genai.Modalities{genai.ModalityText}}, {&genai.RealtimeOptionAudio{InputLanguage: "fr"}}, {genai.RealtimeOptionTranscription{}, genai.RealtimeOptionInstructions("x")}, {genai.RealtimeOptionTranscription{}, &gemini.RealtimeOption{ResumeHandle: "h", ResumeToolCalls: []genai.ToolCall{{ID: "a", Name: "f"}}}}} {
				if s, err := c.ConnectRealtime(t.Context(), append([]genai.RealtimeOption{}, cfg...)...); err == nil || s != nil {
					t.Errorf("accepted config: %+v", cfg)
				}
			}
			_, err := c.ConnectRealtime(t.Context(), genai.RealtimeOptionTranscription{}, &genai.RealtimeOptionAudio{OutputLanguage: "fr-CA"})
			if e, ok := errors.AsType[*base.ErrNotSupported](err); !ok || !slices.Equal(e.Options, []string{"RealtimeOptionAudio.OutputLanguage"}) {
				t.Errorf("transcription output language: got %v, want ErrNotSupported for RealtimeOptionAudio.OutputLanguage", err)
			}
			for _, opt := range []*gemini.RealtimeOption{nil, {Endpoint: "https://example.com"}, {Endpoint: "wss://example.com?key=secret"}, {PingTimeout: -time.Second}, {Compression: gemini.RealtimeCompression{TriggerTokens: 1, TargetTokens: 2}}, {Compression: gemini.RealtimeCompression{TargetTokens: -1}}, {Compression: gemini.RealtimeCompression{Disabled: true, TriggerTokens: 10}},
				{ResumeToolCalls: []genai.ToolCall{{ID: "a", Name: "f"}}},
				{ResumeHandle: "h", ResumeToolCalls: []genai.ToolCall{{ID: "a"}}},
				{ResumeHandle: "h", ResumeToolCalls: []genai.ToolCall{{ID: "a", Name: "f"}, {ID: "a", Name: "f"}}},
				{ResumeHandle: "h", ResumeToolCalls: make([]genai.ToolCall, 1025)},
			} {
				if s, err := c.ConnectRealtime(t.Context(), opt); err == nil || s != nil {
					t.Errorf("accepted option: %+v", opt)
				}
			}
		})
		t.Run("KeepaliveTimeout", func(t *testing.T) {
			t.Parallel()

			// The fake clock only advances once every goroutine waits, so the
			// keepalive cannot expire while the session connects.
			synctest.Test(t, func(t *testing.T) {
				srv := httptest.NewTestServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					ws, err := websocket.Accept(w, r, nil)
					if err != nil {
						t.Error(err)
						return
					}
					t.Cleanup(func() { _ = ws.CloseNow() })
					if _, _, err := ws.Read(r.Context()); err != nil {
						t.Error(err)
						return
					}
					// It reads nothing more, so it answers no ping.
					realtimetest.Write(t, r.Context(), ws, `{"setupComplete":{"sessionId":"live-test"}}`)
				}))
				c, err := gemini.New(t.Context(), genai.ProviderOptionAPIKey("test-live-key"), genai.ProviderOptionModel("gemini-3.8-live"), genai.ProviderOptionModalities{genai.ModalityAudio}, genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper {
					return srv.Client().Transport
				}))
				if err != nil {
					t.Fatal(err)
				}
				start := time.Now()
				s, err := c.ConnectRealtime(t.Context(), &gemini.RealtimeOption{Endpoint: "ws://example.com", PingInterval: 30 * time.Second, PingTimeout: 10 * time.Second})
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { _ = s.Close() })
				next, stop := iter.Pull2(s.Receive(t.Context()))
				_, recvErr, _ := next()
				stop()
				if recvErr == nil || !strings.Contains(recvErr.Error(), "keepalive failed") {
					t.Fatalf("keepalive: %v", recvErr)
				}
				if d := time.Since(start); d != 40*time.Second {
					t.Errorf("failed after %s, want the interval and the timeout", d)
				}
			})
		})
		t.Run("BinaryJSON", func(t *testing.T) {
			t.Parallel()

			endpoint := livePeer(t, func(ctx context.Context, ws *websocket.Conn, _ map[string]any) {
				if err := ws.Write(ctx, websocket.MessageBinary, []byte(`{"serverContent":{"turnComplete":true}}`)); err != nil {
					t.Error(err)
				}
				_, _, _ = ws.Read(ctx)
			})
			s, err := liveClient(t).ConnectRealtime(t.Context(), &gemini.RealtimeOption{Endpoint: endpoint})
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() {
				if err := s.Close(); err != nil {
					t.Error(err)
				}
			})
			realtimetest.Receive(t, s, genai.RealtimeEventTurnDone)
		})
		t.Run("TranscriptionIndependentOfTurn", func(t *testing.T) {
			t.Parallel()

			endpoint := livePeer(t, func(ctx context.Context, ws *websocket.Conn, _ map[string]any) {
				realtimetest.Write(t, ctx, ws, `{"serverContent":{"outputTranscription":{"text":"hello"},"turnComplete":true}}`)
				realtimetest.Write(t, ctx, ws, `{"serverContent":{"outputTranscription":{"text":" world","finished":true}}}`)
				_, _, _ = ws.Read(ctx)
			})
			s, err := liveClient(t).ConnectRealtime(t.Context(), &genai.RealtimeOptionAudio{OutputTranscription: true}, &gemini.RealtimeOption{Endpoint: endpoint})
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() {
				if err := s.Close(); err != nil {
					t.Error(err)
				}
			})
			next, stop := iter.Pull2(s.Receive(t.Context()))
			t.Cleanup(stop)
			for i := range 3 {
				e, err, ok := next()
				if !ok {
					t.Fatal("realtime session ended")
				}
				if err != nil {
					t.Fatal(err)
				}
				if i == 2 && (e.Kind != genai.RealtimeEventTranscriptOutput || !e.Content.Final || e.Content.Text != "hello world") {
					t.Fatalf("late final transcription: %+v", e)
				}
			}
		})
		t.Run("Interruption", func(t *testing.T) {
			t.Parallel()

			endpoint := livePeer(t, func(ctx context.Context, ws *websocket.Conn, _ map[string]any) {
				realtimetest.Write(t, ctx, ws, `{"serverContent":{"interrupted":true,"turnComplete":true},"goAway":{},"sessionResumptionUpdate":{"newHandle":"still-valid","resumable":true}}`)
				_, _, _ = ws.Read(ctx)
			})
			s, err := liveClient(t).ConnectRealtime(t.Context(), &gemini.RealtimeOption{Endpoint: endpoint})
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() {
				if err := s.Close(); err != nil {
					t.Error(err)
				}
			})
			realtimetest.Receive(t, s, genai.RealtimeEventInterrupted)
			realtimetest.Receive(t, s, genai.RealtimeEventGenerationDone)
			realtimetest.Receive(t, s, genai.RealtimeEventTurnDone)
			g := realtimetest.Receive(t, s, genai.RealtimeEventProvider)
			if p, ok := g.ProviderEvent.(*gemini.GoAway); !ok || p.TimeLeft != 0 {
				t.Fatalf("optional duration: %+v", g)
			}
			r := realtimetest.Receive(t, s, genai.RealtimeEventProvider)
			if p, ok := r.ProviderEvent.(*gemini.Resumption); !ok || p.Handle != "still-valid" {
				t.Fatalf("resumption: %+v", r)
			}
		})
		t.Run("ToolResults", func(t *testing.T) {
			t.Parallel()

			got := make(chan map[string]any, 1)
			endpoint := livePeer(t, func(ctx context.Context, ws *websocket.Conn, _ map[string]any) {
				realtimetest.Write(t, ctx, ws, `{"toolCall":{"functionCalls":[{"id":"a","name":"lookup","args":{}},{"id":"b","name":"lookup","args":{}}]}}`)
				got <- realtimetest.Read(t, ctx, ws)
				_, _, _ = ws.Read(ctx)
			})
			s, err := liveClient(t).ConnectRealtime(t.Context(), &genai.RealtimeOptionTools{Tools: []genai.RealtimeTool{{Name: "lookup", Description: "lookup", InputSchemaOverride: jsontext.Value(`{"type":"object"}`)}}}, &gemini.RealtimeOption{Endpoint: endpoint})
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() {
				if err := s.Close(); err != nil {
					t.Error(err)
				}
			})
			realtimetest.Receive(t, s, genai.RealtimeEventContentToolCalls)
			results := []genai.ToolCallResult{{ID: "a", Name: "lookup", Result: "ok"}, {ID: "b", Name: "lookup", Result: "ok"}}
			if err := s.Send(t.Context(), genai.RealtimeInputContent{ToolResults: results}); err != nil {
				t.Fatal(err)
			}
			if _, ok := (<-got)["toolResponse"]; !ok {
				t.Fatal("invalid batch mutated wire or correlation")
			}
		})
		t.Run("Redirects", func(t *testing.T) {
			t.Parallel()

			for _, secure := range []bool{false, true} {
				t.Run(map[bool]string{false: "cross-origin", true: "downgrade"}[secure], func(t *testing.T) {
					t.Parallel()

					visited := make(chan string, 1)
					dest := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
						visited <- r.Header.Get("X-Goog-Api-Key")
						w.WriteHeader(http.StatusForbidden)
					}))
					t.Cleanup(dest.Close)
					handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { http.Redirect(w, r, dest.URL, http.StatusFound) })
					var source *httptest.Server
					if secure {
						source = httptest.NewTLSServer(handler)
					} else {
						source = httptest.NewServer(handler)
					}
					t.Cleanup(source.Close)
					c, err := gemini.New(t.Context(), genai.ProviderOptionAPIKey("test-live-key"), genai.ProviderOptionModel("gemini-3.8-live"), genai.ProviderOptionModalities{genai.ModalityAudio}, genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper { return source.Client().Transport }))
					if err != nil {
						t.Fatal(err)
					}
					endpoint := "ws" + strings.TrimPrefix(source.URL, "http")
					if _, err := c.ConnectRealtime(t.Context(), &gemini.RealtimeOption{Endpoint: endpoint}); err == nil {
						t.Fatal("accepted redirect")
					}
					select {
					case key := <-visited:
						t.Fatalf("redirect destination received a request (credential present=%t)", key != "")
					default:
					}
					if c.HTTPClient().CheckRedirect != nil {
						t.Fatal("mutated caller redirect policy")
					}
				})
			}
			t.Run("stricter caller policy", func(t *testing.T) {
				t.Parallel()

				visited, checked := false, false
				source := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					if r.URL.Path == "/target" {
						visited = true
						w.WriteHeader(http.StatusForbidden)
						return
					}
					http.Redirect(w, r, "/target", http.StatusFound)
				}))
				t.Cleanup(source.Close)
				c := liveClient(t)
				c.HTTPClient().CheckRedirect = func(*http.Request, []*http.Request) error { checked = true; return http.ErrUseLastResponse }
				if _, err := c.ConnectRealtime(t.Context(), &gemini.RealtimeOption{Endpoint: "ws" + strings.TrimPrefix(source.URL, "http")}); err == nil {
					t.Fatal("accepted redirect forbidden by caller")
				}
				if !checked || visited {
					t.Fatalf("caller redirect policy ignored (checked=%t visited=%t)", checked, visited)
				}
			})
		})
	})
	t.Run("New", func(t *testing.T) {
		t.Parallel()

		newClient := func(t *testing.T, model string, opts ...genai.ProviderOption) (*gemini.Client, error) {
			c, err := gemini.New(t.Context(), append(opts, genai.ProviderOptionAPIKey("test"), genai.ProviderOptionModel(model), genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper { return internaltest.NoTransport{T: t} }))...)
			if c != nil {
				internaltest.CleanupCloser(t, c)
			}
			return c, err
		}
		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			for _, tc := range []struct {
				model string
				opts  []genai.ProviderOption
				want  genai.Modalities
			}{
				{"gemini-3.8-live", nil, genai.Modalities{genai.ModalityAudio}},
				{"gemini-4-live", []genai.ProviderOption{genai.ProviderOptionModalities{genai.ModalityAudio}}, genai.Modalities{genai.ModalityAudio}},
				{"gemini-3.5-transcribe-live", nil, genai.Modalities{genai.ModalityText}},
			} {
				t.Run(tc.model, func(t *testing.T) {
					t.Parallel()

					c, err := newClient(t, tc.model, tc.opts...)
					if err != nil {
						t.Fatal(err)
					}
					if got := c.OutputModalities(); !slices.Equal(got, tc.want) {
						t.Fatalf("modalities %v, want %v", got, tc.want)
					}
				})
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			t.Run("chat with audio alone", func(t *testing.T) {
				t.Parallel()

				for _, tc := range []struct {
					model string
					opts  []genai.ProviderOption
					want  string
				}{
					// A live model speaks only in realtime sessions.
					{"gemini-4-live", nil, `chat cannot produce audio with model "gemini-4-live"; use ConnectRealtime: not supported: ProviderOptionModalities`},
					// A speech model has no realtime session.
					{"gemini-3.8-flash-lite-tts", []genai.ProviderOption{genai.ProviderOptionModalities{genai.ModalityAudio}}, `chat cannot produce audio with model "gemini-3.8-flash-lite-tts"; use GenSyncRaw with an audio response modality: not supported: ProviderOptionModalities`},
				} {
					t.Run(tc.model, func(t *testing.T) {
						t.Parallel()

						c, err := newClient(t, tc.model, tc.opts...)
						if err != nil {
							t.Fatal(err)
						}
						// Chat cannot speak, so it refuses before sending a request.
						for name, err := range internaltest.ChatErrors(t, c) {
							if !internaltest.IsNotSupported(err) || err.Error() != tc.want {
								t.Fatalf("%s: %v", name, err)
							}
						}
					})
				}
			})
			t.Run("live text", func(t *testing.T) {
				t.Parallel()

				const want = "unexpected option Modalities text, model gemini-4-live supports only audio"
				if _, err := newClient(t, "gemini-4-live", genai.ProviderOptionModalities{genai.ModalityText}); err == nil || err.Error() != want {
					t.Fatalf("got %v, want %q", err, want)
				}
			})
			t.Run("embedding preference", func(t *testing.T) {
				t.Parallel()

				c, err := gemini.New(t.Context(), genai.ProviderOptionAPIKey("test"), genai.ModelCheap, genai.ProviderOptionModalities{genai.ModalityEmbedding}, genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper { return internaltest.NoTransport{T: t} }))
				if err == nil || c != nil {
					t.Fatalf("client %v, error %v", c, err)
				}
			})
		})
	})

	testRecorder := internaltest.NewRecords()
	t.Cleanup(func() {
		if err := testRecorder.Close(); err != nil {
			t.Error(err)
		}
	})
	cl, err2 := getClientInner(t, "", nil, nil, func(h http.RoundTripper) http.RoundTripper {
		return testRecorder.RecordWithName(t, t.Name()+"/Warmup", h)
	})
	if err2 != nil {
		t.Fatal(err2)
	}
	cachedModels, err2 := cl.ListModels(t.Context())
	if err2 != nil {
		t.Fatal(err2)
	}
	getClient := func(t *testing.T, m string) genai.Provider {
		ci, err := getClientInner(t, m, nil, cachedModels, func(h http.RoundTripper) http.RoundTripper {
			return testRecorder.Record(t, h)
		})
		if err != nil {
			t.Fatal(err)
		}
		return ci
	}

	// continuationClient replies with one scripted response per
	// generateContent or streamGenerateContent request and returns the decoded
	// request bodies. A response starting with {"error" has status 400. A
	// stream response is an SSE body that breaks with io.ErrUnexpectedEOF
	// unless it ends with a blank line.
	continuationClient := func(t *testing.T, responses ...string) (genai.Provider, *[]map[string]any) {
		var reqs []map[string]any
		c, err := gemini.New(t.Context(), genai.ProviderOptionAPIKey("test"), genai.ProviderOptionModel("gemini-4-hydrogen"), genai.ProviderOptionModalities{genai.ModalityText}, genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper {
			return speechTransport(func(r *http.Request) (*http.Response, error) {
				const prefix = "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-hydrogen:"
				stream := false
				switch r.URL.String() {
				case prefix + "generateContent":
				case prefix + "streamGenerateContent?alt=sse":
					stream = true
				default:
					t.Fatalf("unexpected URL %s", r.URL)
				}
				var body map[string]any
				if err := json.UnmarshalRead(r.Body, &body); err != nil {
					t.Fatal(err)
				}
				reqs = append(reqs, body)
				if len(reqs) > len(responses) {
					t.Fatalf("unexpected request #%d", len(reqs))
				}
				resp := responses[len(reqs)-1]
				switch {
				case strings.HasPrefix(resp, `{"error"`):
					return speechResponse(r, http.StatusBadRequest, "application/json", resp), nil
				case !stream:
					return speechResponse(r, http.StatusOK, "application/json", resp), nil
				}
				out := speechResponse(r, http.StatusOK, "text/event-stream", resp)
				if !strings.HasSuffix(resp, "\n\n") {
					out.Body = io.NopCloser(io.MultiReader(strings.NewReader(resp), iotest.ErrReader(io.ErrUnexpectedEOF)))
				}
				return out, nil
			})
		}))
		if err != nil {
			t.Fatal(err)
		}
		internaltest.CleanupCloser(t, c)
		return c, &reqs
	}

	t.Run("GenSync", func(t *testing.T) {
		t.Parallel()

		t.Run("recorded audio understanding", func(t *testing.T) {
			t.Parallel()

			p, err := getClientInner(t, "gemini-flash-lite-latest", nil, cachedModels, func(h http.RoundTripper) http.RoundTripper {
				return testRecorder.RecordWithName(t, "TestClient/Transcribe/audio_understanding", h)
			})
			if err != nil {
				t.Fatal(err)
			}
			internaltest.CleanupCloser(t, p)
			f, err := os.Open("../../scoreboard/testdata/audio.wav")
			if err != nil {
				t.Fatal(err)
			}
			internaltest.CleanupCloser(t, f)
			out, err := p.GenSync(t.Context(), genai.Messages{{Requests: []genai.Request{{Text: "Transcribe the attached audio. Return only the transcript text, with no commentary."}, {Doc: genai.Doc{Filename: "audio.wav", Src: f}}}}}, &genai.GenOptionText{SystemPrompt: "You are a speech recognition engine. Return only the spoken words."})
			if err != nil || strings.Trim(strings.ToLower(out.String()), " .\n") != "orange" {
				t.Fatalf("audio understanding %q: %v", out.String(), err)
			}
		})
		hop := func(text, token string) string {
			return `{"candidates":[{"content":{"role":"model","parts":[{"text":"` + text + `"}]},"finishReason":"CONTINUATION","continuationToken":"` + token + `"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5,"thoughtsTokenCount":2,"totalTokenCount":17},"modelVersion":"gemini-4-hydrogen","responseId":"r"}`
		}
		msgs := genai.Messages{genai.NewTextMessage("Count.")}
		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			t.Run("repeated token", func(t *testing.T) {
				t.Parallel()

				c, reqs := continuationClient(t, hop("Hello ", "AQI="), hop("world", "AQI="))
				res, err := c.GenSync(t.Context(), msgs)
				if err != nil {
					t.Fatal(err)
				}
				if len(*reqs) != 2 {
					t.Fatalf("requests: %d", len(*reqs))
				}
				first, second := (*reqs)[0], (*reqs)[1]
				if second["continuationToken"] != "AQI=" {
					t.Fatalf("continuationToken: %v", second["continuationToken"])
				}
				delete(second, "continuationToken")
				if diff := cmp.Diff(first, second); diff != "" {
					t.Fatalf("continuation request differs (-first +second):\n%s", diff)
				}
				want := genai.Result{
					Replies:  []genai.Reply{{Text: "Hello "}, {Text: "world"}},
					Usage:    genai.Usage{InputTokens: 20, ReasoningTokens: 4, OutputTokens: 14, TotalTokens: 34, FinishReason: genai.Pending},
					Logprobs: [][]genai.Logprob{},
				}
				if diff := cmp.Diff(want, res); diff != "" {
					t.Fatalf("result (-want +got):\n%s", diff)
				}
			})
			t.Run("request cap", func(t *testing.T) {
				t.Parallel()

				// Sole proof of the GenSync 5-request cap: a fifth reply still
				// stopped at the decode limit ends the call with genai.Pending.
				c, reqs := continuationClient(t, hop("a", "AQI="), hop("b", "AQM="), hop("c", "AQQ="), hop("d", "AQU="), hop("e", "AQY="))
				res, err := c.GenSync(t.Context(), msgs)
				if err != nil {
					t.Fatal(err)
				}
				toks := make([]any, 0, len(*reqs))
				for _, r := range *reqs {
					toks = append(toks, r["continuationToken"])
				}
				if diff := cmp.Diff([]any{nil, "AQI=", "AQM=", "AQQ=", "AQU="}, toks); diff != "" {
					t.Fatalf("request tokens (-want +got):\n%s", diff)
				}
				want := genai.Result{
					Replies:  []genai.Reply{{Text: "a"}, {Text: "b"}, {Text: "c"}, {Text: "d"}, {Text: "e"}},
					Usage:    genai.Usage{InputTokens: 50, ReasoningTokens: 10, OutputTokens: 35, TotalTokens: 85, FinishReason: genai.Pending},
					Logprobs: [][]genai.Logprob{},
				}
				if diff := cmp.Diff(want, res); diff != "" {
					t.Fatalf("result (-want +got):\n%s", diff)
				}
			})
			t.Run("opt-out", func(t *testing.T) {
				t.Parallel()

				// Sole proof that DisableContinuation makes GenSync send one
				// request and end with genai.Pending.
				c, reqs := continuationClient(t, hop("a", "AQI="))
				res, err := c.GenSync(t.Context(), msgs, &gemini.GenOption{DisableContinuation: true})
				if err != nil {
					t.Fatal(err)
				}
				if len(*reqs) != 1 || res.Usage.FinishReason != genai.Pending {
					t.Fatalf("requests %d, finish reason %q", len(*reqs), res.Usage.FinishReason)
				}
			})
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			t.Run("blocked", func(t *testing.T) {
				t.Parallel()

				c, reqs := continuationClient(t, `{"promptFeedback":{"blockReason":"PROHIBITED_CONTENT"},"usageMetadata":{"promptTokenCount":10,"totalTokenCount":10},"modelVersion":"gemini-4-hydrogen","responseId":"r"}`)
				res, err := c.GenSync(t.Context(), msgs)
				if err == nil || err.Error() != "prompt blocked: PROHIBITED_CONTENT" || len(*reqs) != 1 || res.Usage.InputTokens != 10 {
					t.Fatalf("requests %d, usage %+v: %v", len(*reqs), res.Usage, err)
				}
			})
			t.Run("after progress", func(t *testing.T) {
				t.Parallel()

				c, _ := continuationClient(t, hop("Hello ", "AQI="), `{"error":{"code":400,"message":"bad token","status":"INVALID_ARGUMENT"}}`)
				res, err := c.GenSync(t.Context(), msgs)
				ce, ok := errors.AsType[*gemini.ContinuationInterruptedError](err)
				if !ok || !bytes.Equal(ce.ContinuationToken, []byte{1, 2}) {
					t.Fatalf("unexpected error: %v", err)
				}
				if _, ok := errors.AsType[*gemini.ErrorResponse](err); !ok {
					t.Fatalf("cause not wrapped: %v", err)
				}
				if res.String() != "Hello " || res.Usage.FinishReason != genai.Pending {
					t.Fatalf("partial result %q %q", res.String(), res.Usage.FinishReason)
				}
			})
			t.Run("later hop result", func(t *testing.T) {
				t.Parallel()

				c, _ := continuationClient(t, hop("Hello ", "AQI="), `{"candidates":[],"usageMetadata":{"promptTokenCount":10,"totalTokenCount":10},"modelVersion":"gemini-4-hydrogen","responseId":"r"}`)
				res, err := c.GenSync(t.Context(), msgs)
				if _, ok := errors.AsType[*gemini.ContinuationInterruptedError](err); !ok || res.String() != "Hello " {
					t.Fatalf("partial result %q: %v", res.String(), err)
				}
			})
		})
	})

	t.Run("GenStream", func(t *testing.T) {
		t.Parallel()

		// chunk is one SSE event with text, an optional finish reason and
		// continuation token, and the hop's running output token count.
		chunk := func(text, finish, token string, output int64) string {
			c := `"content":{"role":"model","parts":[{"text":"` + text + `"}]}`
			if finish != "" {
				c += `,"finishReason":"` + finish + `"`
			}
			if token != "" {
				c += `,"continuationToken":"` + token + `"`
			}
			return `data: {"candidates":[{` + c + `}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":` + strconv.FormatInt(output, 10) + `,"totalTokenCount":` + strconv.FormatInt(10+output, 10) + `},"modelVersion":"gemini-4-hydrogen","responseId":"r"}` + "\n\n"
		}
		msgs := genai.Messages{genai.NewTextMessage("Count.")}
		// run streams msgs and returns the yielded text fragments.
		run := func(t *testing.T, c genai.Provider, opts ...genai.GenOption) ([]string, genai.Result, error) {
			fragments, finish := c.GenStream(t.Context(), msgs, opts...)
			var got []string
			for f := range fragments {
				got = append(got, f.Text)
			}
			res, err := finish()
			return got, res, err
		}
		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			t.Run("resume", func(t *testing.T) {
				t.Parallel()

				// Sole proof that GenStream resends the original request with
				// each new token and sums usage across hops: the first stream
				// breaks after a checkpoint, the second stops at the decode limit.
				c, reqs := continuationClient(t,
					chunk("Hello ", "", "", 1)+strings.TrimSuffix(chunk("big ", "", "AQI=", 2), "\n"),
					chunk("wide ", "", "", 1)+chunk("open ", "CONTINUATION", "AQM=", 4),
					chunk("world", "STOP", "", 3))
				got, res, err := run(t, c)
				if err != nil {
					t.Fatal(err)
				}
				if diff := cmp.Diff([]string{"Hello ", "big ", "wide ", "open ", "world"}, got); diff != "" {
					t.Fatalf("fragments (-want +got):\n%s", diff)
				}
				if len(*reqs) != 3 {
					t.Fatalf("requests: %d", len(*reqs))
				}
				for i, want := range []string{"AQI=", "AQM="} {
					req := (*reqs)[i+1]
					if req["continuationToken"] != want {
						t.Fatalf("request #%d continuationToken: %v", i+1, req["continuationToken"])
					}
					delete(req, "continuationToken")
					if diff := cmp.Diff((*reqs)[0], req); diff != "" {
						t.Fatalf("request #%d differs (-first +got):\n%s", i+1, diff)
					}
				}
				want := genai.Usage{InputTokens: 30, OutputTokens: 9, TotalTokens: 39, FinishReason: genai.FinishedStop}
				if diff := cmp.Diff(want, res.Usage); diff != "" {
					t.Fatalf("usage (-want +got):\n%s", diff)
				}
			})
			t.Run("opt-out", func(t *testing.T) {
				t.Parallel()

				// Sole proof that DisableContinuation makes GenStream send one
				// request and end with genai.Pending.
				c, reqs := continuationClient(t, chunk("a", "CONTINUATION", "AQI=", 1))
				_, res, err := run(t, c, &gemini.GenOption{DisableContinuation: true})
				if err != nil {
					t.Fatal(err)
				}
				if len(*reqs) != 1 || res.Usage.FinishReason != genai.Pending {
					t.Fatalf("requests %d, finish reason %q", len(*reqs), res.Usage.FinishReason)
				}
			})
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			t.Run("blocked", func(t *testing.T) {
				t.Parallel()

				// A blocked prompt ends the run despite the checkpoint.
				c, reqs := continuationClient(t, chunk("Hello ", "", "AQI=", 2), `data: {"promptFeedback":{"blockReason":"SAFETY","blockReasonMessage":"unsafe"},"usageMetadata":{"promptTokenCount":10,"totalTokenCount":10},"modelVersion":"gemini-4-hydrogen","responseId":"r"}`+"\n\n")
				got, res, err := run(t, c)
				ce, ok := errors.AsType[*gemini.ContinuationInterruptedError](err)
				if !ok || !bytes.Equal(ce.ContinuationToken, []byte{1, 2}) || ce.Err.Error() != "prompt blocked: SAFETY: unsafe" {
					t.Fatalf("unexpected error: %v", err)
				}
				if len(*reqs) != 2 || !slices.Equal(got, []string{"Hello "}) || res.Usage.InputTokens != 20 {
					t.Fatalf("requests %d, fragments %q, usage %+v", len(*reqs), got, res.Usage)
				}
			})
			t.Run("request cap without progress", func(t *testing.T) {
				t.Parallel()

				// Proves the 5-request cap: each drop retries the checkpoint
				// until the fifth request, whose drop is returned wrapped.
				c, reqs := continuationClient(t, chunk("Hello ", "", "AQI=", 2), "", "", "", "")
				got, res, err := run(t, c)
				ce, ok := errors.AsType[*gemini.ContinuationInterruptedError](err)
				if !ok || !bytes.Equal(ce.ContinuationToken, []byte{1, 2}) || !errors.Is(err, io.ErrUnexpectedEOF) {
					t.Fatalf("unexpected error: %v", err)
				}
				if len(*reqs) != 5 || !slices.Equal(got, []string{"Hello "}) || res.Usage.OutputTokens != 2 {
					t.Fatalf("requests %d, fragments %q, usage %+v", len(*reqs), got, res.Usage)
				}
			})
			t.Run("clean close at cap", func(t *testing.T) {
				t.Parallel()

				// Streams closed between events after a new checkpoint are
				// resumed until the fifth request; its truncated reply fails.
				c, reqs := continuationClient(t, chunk("a", "", "AQI=", 1), chunk("b", "", "AQM=", 1), chunk("c", "", "AQQ=", 1), chunk("d", "", "AQU=", 1), chunk("e", "", "AQY=", 1))
				got, _, err := run(t, c)
				ce, ok := errors.AsType[*gemini.ContinuationInterruptedError](err)
				if !ok || !bytes.Equal(ce.ContinuationToken, []byte{1, 6}) || !errors.Is(err, io.ErrUnexpectedEOF) {
					t.Fatalf("unexpected error: %v", err)
				}
				if len(*reqs) != 5 || !slices.Equal(got, []string{"a", "b", "c", "d", "e"}) {
					t.Fatalf("requests %d, fragments %q", len(*reqs), got)
				}
			})
			t.Run("drop after content", func(t *testing.T) {
				t.Parallel()

				// Retrying the checkpoint would repeat the content yielded
				// since it.
				c, reqs := continuationClient(t, chunk("Hello ", "CONTINUATION", "AQI=", 2), strings.TrimSuffix(chunk("big", "", "", 1), "\n"))
				got, _, err := run(t, c)
				ce, ok := errors.AsType[*gemini.ContinuationInterruptedError](err)
				if !ok || !bytes.Equal(ce.ContinuationToken, []byte{1, 2}) || !errors.Is(err, io.ErrUnexpectedEOF) {
					t.Fatalf("unexpected error: %v", err)
				}
				if len(*reqs) != 2 || !slices.Equal(got, []string{"Hello ", "big"}) {
					t.Fatalf("requests %d, fragments %q", len(*reqs), got)
				}
			})
			t.Run("drop after MAX_TOKENS", func(t *testing.T) {
				t.Parallel()

				// gemini-4 attaches a token to MAX_TOKENS; it is never resumed.
				c, reqs := continuationClient(t, strings.TrimSuffix(chunk("Hello ", "MAX_TOKENS", "AQI=", 2), "\n"))
				_, _, err := run(t, c)
				if _, ok := errors.AsType[*gemini.ContinuationInterruptedError](err); ok || !errors.Is(err, io.ErrUnexpectedEOF) || len(*reqs) != 1 {
					t.Fatalf("requests %d: %v", len(*reqs), err)
				}
			})
			t.Run("drop then empty streams", func(t *testing.T) {
				t.Parallel()

				// The remembered drop is the result once the cap stops the retries.
				c, reqs := continuationClient(t, strings.TrimSuffix(chunk("Hello ", "", "AQI=", 2), "\n"), "\n\n", "\n\n", "\n\n", "\n\n")
				_, _, err := run(t, c)
				if !errors.Is(err, io.ErrUnexpectedEOF) || len(*reqs) != 5 {
					t.Fatalf("requests %d: %v", len(*reqs), err)
				}
			})
			t.Run("canceled", func(t *testing.T) {
				t.Parallel()

				c, reqs := continuationClient(t, strings.TrimSuffix(chunk("Hello ", "", "AQI=", 2), "\n"))
				ctx, cancel := context.WithCancel(t.Context())
				t.Cleanup(cancel)
				fragments, finish := c.GenStream(ctx, msgs)
				for range fragments {
					cancel()
				}
				if _, err := finish(); !errors.Is(err, io.ErrUnexpectedEOF) || len(*reqs) != 1 {
					t.Fatalf("requests %d: %v", len(*reqs), err)
				}
			})
			t.Run("API error", func(t *testing.T) {
				t.Parallel()

				// Sole proof that GenStream does not retry an API error on a
				// continuation request and returns it wrapped.
				c, reqs := continuationClient(t, chunk("Hello ", "CONTINUATION", "AQI=", 2), `{"error":{"code":400,"message":"bad token","status":"INVALID_ARGUMENT"}}`)
				_, _, err := run(t, c)
				if _, ok := errors.AsType[*gemini.ContinuationInterruptedError](err); !ok || len(*reqs) != 2 {
					t.Fatalf("requests %d: %v", len(*reqs), err)
				}
				if _, ok := errors.AsType[*gemini.ErrorResponse](err); !ok {
					t.Fatalf("cause not wrapped: %v", err)
				}
			})
		})
	})

	t.Run("raw speech", func(t *testing.T) {
		t.Parallel()

		request := func() *gemini.ChatRequest {
			req := &gemini.ChatRequest{Contents: []gemini.Content{{Role: "user", Parts: []gemini.Part{{Text: "Say: hello."}}}}}
			req.GenerationConfig.ResponseModalities = []gemini.Modality{gemini.ModalityAudio}
			req.GenerationConfig.SpeechConfig.VoiceConfig.PrebuiltVoiceConfig.VoiceName = "Kore"
			return req
		}
		check := func(t *testing.T, m *genai.Message) {
			if len(m.Replies) != 1 || m.Replies[0].Doc.Filename != "content.wav" {
				t.Fatalf("got %+v", m.Replies)
			}
			_, b, err := m.Replies[0].Doc.Read(1 << 20)
			if err != nil {
				t.Fatal(err)
			}
			pcm, rate, err := smoke.DecodePCM16WAV(b)
			if err != nil {
				t.Fatal(err)
			}
			if seconds := float64(len(pcm)) / 2 / float64(rate); rate != 24000 || seconds < 0.2 || seconds > 5 {
				t.Fatalf("got %g s at %d Hz", seconds, rate)
			}
		}
		t.Run("GenSyncRaw", func(t *testing.T) {
			t.Parallel()

			var resp gemini.ChatResponse
			c := internaltest.AssertType[*gemini.Client](t, getClient(t, "gemini-3.1-flash-tts-preview"))
			if err := c.GenSyncRaw(t.Context(), request(), &resp); err != nil {
				t.Fatal(err)
			}
			res, err := resp.ToResult()
			if err != nil {
				t.Fatal(err)
			}
			check(t, &res.Message)
		})
		t.Run("GenStreamRaw", func(t *testing.T) {
			t.Parallel()

			c := internaltest.AssertType[*gemini.Client](t, getClient(t, "gemini-3.1-flash-tts-preview"))
			chunks, finishRaw := c.GenStreamRaw(t.Context(), request())
			replies, finish := gemini.ProcessStream(chunks)
			var m genai.Message
			for r := range replies {
				if err := m.Accumulate(&r); err != nil {
					t.Fatal(err)
				}
			}
			if _, _, err := finish(); err != nil {
				t.Fatal(err)
			}
			if err := finishRaw(); err != nil {
				t.Fatal(err)
			}
			check(t, &m)
		})
	})
	t.Run("InteractionRaw", func(t *testing.T) {
		t.Parallel()

		t.Run("recorded", func(t *testing.T) {
			t.Parallel()

			p, err := getClientInner(t, "gemini-3.5-transcribe", nil, cachedModels, func(h http.RoundTripper) http.RoundTripper {
				return testRecorder.RecordWithName(t, "TestClient/Transcribe/recorded", h)
			})
			if err != nil {
				t.Fatal(err)
			}
			internaltest.CleanupCloser(t, p)
			f, err := os.Open("../../scoreboard/testdata/audio.wav")
			if err != nil {
				t.Fatal(err)
			}
			internaltest.CleanupCloser(t, f)
			var out gemini.InteractionResponse
			client, ok := p.(*gemini.Client)
			if !ok {
				t.Fatalf("unexpected provider type %T", p)
			}
			if err := client.InteractionRaw(t.Context(), &gemini.InteractionRequest{Model: "gemini-3.5-transcribe", Store: new(false), Input: []gemini.InteractionContent{{Type: gemini.InteractionAudio, MIMEType: "audio/wav", Source: f}}}, &out); err != nil {
				t.Fatal(err)
			}
			if out.Status != gemini.InteractionCompleted || len(out.Steps) != 1 || len(out.Steps[0].Content) != 1 || strings.Trim(strings.ToLower(out.Steps[0].Content[0].Text), " .\n") != "orange" {
				t.Fatalf("native transcription resource: %+v", out)
			}
		})

		t.Run("canceled retry upload", func(t *testing.T) {
			t.Parallel()

			ctx, cancel := context.WithCancel(t.Context())
			t.Cleanup(cancel)
			var abandoned io.ReadCloser
			var reopen func() (io.ReadCloser, error)
			calls := 0
			c, err := gemini.New(ctx, genai.ProviderOptionAPIKey("speech-test-key"), genai.ProviderOptionModel("gemini-3.5-transcribe"), genai.ProviderOptionModalities{genai.ModalityText}, genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper {
				return &roundtrippers.Retry{Transport: speechTransport(func(r *http.Request) (*http.Response, error) {
					defer func() { _ = r.Body.Close() }()
					calls++
					reopen = r.GetBody
					// Abandon a replay body without closing it; only cancellation can revoke it.
					var err error
					if abandoned, err = reopen(); err != nil {
						return nil, err
					}
					return speechResponse(r, http.StatusServiceUnavailable, "application/json", `{"error":{"code":503,"status":"UNAVAILABLE","message":"retry"}}`), nil
				}), TimeAfter: func(time.Duration) <-chan time.Time {
					cancel()
					return make(chan time.Time)
				}}
			}))
			if err != nil {
				t.Fatal(err)
			}
			internaltest.CleanupCloser(t, c)
			var out gemini.InteractionResponse
			err = c.InteractionRaw(ctx, &gemini.InteractionRequest{Model: "gemini-3.5-transcribe", Input: []gemini.InteractionContent{{Type: gemini.InteractionAudio, MIMEType: "audio/wav", Source: strings.NewReader("audio")}}}, &out)
			if err == nil || calls != 1 || abandoned == nil {
				t.Fatalf("retry cancellation: %v, calls %d, body %v", err, calls, abandoned != nil)
			}
			if _, err := abandoned.Read(make([]byte, 1)); !errors.Is(err, context.Canceled) {
				t.Fatalf("canceled upload stayed readable: %v", err)
			}
			if err := abandoned.Close(); err != nil {
				t.Fatal(err)
			}
			if body, err := reopen(); !errors.Is(err, context.Canceled) {
				if body != nil {
					_ = body.Close()
				}
				t.Fatalf("canceled upload admitted retry: %v", err)
			}
		})
		t.Run("early response upload", func(t *testing.T) {
			t.Parallel()

			var wg sync.WaitGroup
			ctx, cancel := context.WithCancel(t.Context())
			t.Cleanup(wg.Wait)
			t.Cleanup(cancel)
			resume := make(chan struct{}, 1)
			result := make(chan struct {
				data []byte
				err  error
			}, 1)
			var reopen func() (io.ReadCloser, error)
			source := strings.NewReader("encoded audio")
			c, err := gemini.New(ctx, genai.ProviderOptionAPIKey("speech-test-key"), genai.ProviderOptionModel("gemini-3.5-transcribe"), genai.ProviderOptionModalities{genai.ModalityText}, genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper {
				return speechTransport(func(r *http.Request) (*http.Response, error) {
					reopen = r.GetBody
					prefix := make([]byte, 16)
					if _, err := io.ReadFull(r.Body, prefix); err != nil {
						return nil, err
					}
					wg.Go(func() {
						select {
						case <-resume:
						case <-ctx.Done():
						}
						data, err := io.ReadAll(r.Body)
						err = errors.Join(err, r.Body.Close())
						result <- struct {
							data []byte
							err  error
						}{append(prefix, data...), err} //nolint:makezero // prefix already contains the consumed request bytes.
					})
					return speechResponse(r, 200, "application/json", `{"status":"completed"}`), nil
				})
			}))
			if err != nil {
				t.Fatal(err)
			}
			internaltest.CleanupCloser(t, c)
			var out gemini.InteractionResponse
			if err := c.InteractionRaw(ctx, &gemini.InteractionRequest{Model: "gemini-3.5-transcribe", Input: []gemini.InteractionContent{{Type: gemini.InteractionAudio, MIMEType: "audio/wav", Source: source}}}, &out); err != nil {
				t.Fatal(err)
			}
			// The source is caller-owned again while the transport still uploads.
			source.Reset("caller replaced the source")
			replay, err := reopen()
			if err != nil {
				t.Fatal(err)
			}
			full, replayErr := io.ReadAll(replay)
			if err := errors.Join(replayErr, replay.Close()); err != nil {
				t.Fatal(err)
			}
			resume <- struct{}{}
			uploaded := <-result
			if uploaded.err != nil || !bytes.Equal(full, uploaded.data) {
				t.Fatalf("post-response upload: %v", uploaded.err)
			}
			var request struct {
				Input []struct {
					Data string `json:"data"`
				} `json:"input"`
			}
			if err := json.Unmarshal(uploaded.data, &request); err != nil {
				t.Fatal(err)
			}
			if len(request.Input) != 1 || request.Input[0].Data != "ZW5jb2RlZCBhdWRpbw==" {
				t.Fatalf("upload changed after source ownership returned: %+v", request)
			}
			if body, err := reopen(); err == nil {
				_ = body.Close()
				t.Fatal("completed upload admitted a late retry")
			}
		})

		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			source := strings.NewReader("audio")
			in := &gemini.InteractionRequest{Model: "gemini-3.5-transcribe", Store: new(false), Stream: true, MaxResponseBytes: 4096,
				Input:            []gemini.InteractionContent{{Type: gemini.InteractionText, Text: "Words"}, {Type: gemini.InteractionAudio, MIMEType: "audio/wav", Source: source}},
				GenerationConfig: &gemini.InteractionGenerationConfig{TranscriptionConfig: &gemini.InteractionTranscriptionConfig{LanguageCodes: []string{"en-US"}, Mode: &gemini.InteractionTranscriptionMode{Type: gemini.InteractionTranscriptionVerbatim, DiarizationMode: "speaker", TimestampGranularities: []string{"word"}}}},
			}
			closed := false
			c := speechClient(t, in.Model, func(r *http.Request) (*http.Response, error) {
				var got map[string]any
				if err := json.UnmarshalRead(r.Body, &got); err != nil {
					return nil, err
				}
				var want map[string]any
				if err := json.Unmarshal([]byte(`{"model":"gemini-3.5-transcribe","store":false,"input":[{"type":"text","text":"Words"},{"type":"audio","mime_type":"audio/wav","data":"YXVkaW8="}],"generation_config":{"transcription_config":{"language_codes":["en-US"],"mode":{"type":"verbatim","diarization_mode":"speaker","timestamp_granularities":["word"]}}}}`), &want); err != nil {
					t.Fatal(err)
				}
				if diff := cmp.Diff(want, got); diff != "" {
					t.Fatalf("request (-want +got): %s", diff)
				}
				resp := speechResponse(r, 200, "application/json", `{"id":"interactions/1","model":"gemini-3.5-transcribe","status":"completed","created":"2026-11-05T00:00:00Z","steps":[{"type":"model_output","content":[{"type":"text","text":"Hello","annotations":[{"type":"word_info","text":"Hello","speaker":"spk_1","start_index":0,"end_index":5,"start_offset":"0.100s","end_offset":"0.400s"}]}]}],"usage":{"total_tokens":12,"input_tokens_by_modality":[{"modality":"audio","tokens":10}]}}`)
				resp.Body = &speechCloseBody{ReadCloser: resp.Body, close: func() { closed = true }}
				return resp, nil
			})
			var out gemini.InteractionResponse
			if err := c.InteractionRaw(t.Context(), in, &out); err != nil {
				t.Fatal(err)
			}
			word := out.Steps[0].Content[0].Annotations[0]
			if !closed || !in.Stream || source.Len() != 0 || out.ID != "interactions/1" || out.Usage.TotalTokens != 12 || out.Usage.InputTokensByModality[0].Modality != gemini.InteractionModalityAudio || word.Type != gemini.InteractionWordInfo || word.Speaker != "spk_1" || word.StartIndex == nil || *word.StartIndex != 0 || word.EndOffset != "0.400s" {
				t.Fatalf("raw response/ownership: %+v, word %+v", out, word)
			}
		})
		t.Run("resume", func(t *testing.T) {
			t.Parallel()

			// A stored interaction resumes without input.
			c := speechClient(t, "gemini-3.5-transcribe", func(r *http.Request) (*http.Response, error) {
				var got map[string]any
				if err := json.UnmarshalRead(r.Body, &got); err != nil {
					return nil, err
				}
				want := map[string]any{"model": "gemini-3.5-transcribe", "previous_interaction_id": "interactions/1", "continuation_token": "t1"}
				if diff := cmp.Diff(want, got); diff != "" {
					t.Fatalf("request (-want +got): %s", diff)
				}
				return speechResponse(r, 200, "application/json", `{"id":"interactions/2","status":"requires_continuation","continuation_token":"t2"}`), nil
			})
			var out gemini.InteractionResponse
			if err := c.InteractionRaw(t.Context(), &gemini.InteractionRequest{Model: "gemini-3.5-transcribe", PreviousInteractionID: "interactions/1", ContinuationToken: "t1"}, &out); err != nil {
				t.Fatal(err)
			}
			if out.Status != gemini.InteractionRequiresContinuation || out.ContinuationToken != "t2" {
				t.Fatalf("resumed interaction: %+v", out)
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			for _, tc := range []struct {
				name string
				in   *gemini.InteractionRequest
			}{
				{"nil", nil},
				{"missing", &gemini.InteractionRequest{}},
				{"no input", &gemini.InteractionRequest{Model: "speech"}},
				{"resume without token", &gemini.InteractionRequest{Model: "speech", PreviousInteractionID: "interactions/1"}},
				{"response limit", &gemini.InteractionRequest{Model: "speech", MaxResponseBytes: -1, Input: []gemini.InteractionContent{{Type: gemini.InteractionText, Text: "hello"}}}},
				{"text audio", &gemini.InteractionRequest{Model: "speech", Input: []gemini.InteractionContent{{Type: gemini.InteractionText, Source: strings.NewReader("audio")}}}},
				{"ambiguous audio", &gemini.InteractionRequest{Model: "speech", Input: []gemini.InteractionContent{{Type: gemini.InteractionAudio, MIMEType: "audio/wav", Source: strings.NewReader("audio"), Data: "YXVkaW8="}}}},
				{"unsupported", &gemini.InteractionRequest{Model: "speech", Input: []gemini.InteractionContent{{Type: "image"}}}},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()

					c := speechClient(t, "gemini-3.5-transcribe", func(*http.Request) (*http.Response, error) {
						t.Fatal("invalid raw request sent")
						return nil, errors.New("unexpected request")
					})
					out := gemini.InteractionResponse{ID: "stale"}
					if err := c.InteractionRaw(t.Context(), tc.in, &out); err == nil || out.ID != "" {
						t.Fatalf("invalid raw request: %+v", out)
					}
				})
			}
		})
	})

	t.Run("InteractionStreamRaw", func(t *testing.T) {
		t.Parallel()

		t.Run("unstarted", func(t *testing.T) {
			t.Parallel()

			closed := false
			c := speechClient(t, "gemini-3.5-transcribe", func(r *http.Request) (*http.Response, error) {
				resp := speechResponse(r, 200, "text/event-stream", "must not read")
				resp.Body = &speechCloseBody{ReadCloser: resp.Body, close: func() { closed = true }}
				return resp, nil
			})
			events, finish := c.InteractionStreamRaw(t.Context(), &gemini.InteractionRequest{Model: "gemini-3.5-transcribe", Input: []gemini.InteractionContent{{Type: gemini.InteractionAudio, URI: "https://audio.example/a.wav", MIMEType: "audio/wav"}}})
			if err := finish(); err != nil || !closed {
				t.Fatalf("unstarted cleanup: %v, closed %v", err, closed)
			}
			for range events {
				t.Fatal("closed stream yielded an event")
			}
			if err := finish(); err != nil {
				t.Fatal(err)
			}
		})

		t.Run("requires_continuation", func(t *testing.T) {
			t.Parallel()

			// Neither the status update nor the final interaction at the decode
			// limit is an error.
			c := speechClient(t, "gemini-3.5-transcribe", func(r *http.Request) (*http.Response, error) {
				return speechResponse(r, 200, "text/event-stream", "data: "+strings.Join([]string{
					`{"event_type":"interaction.created","interaction":{"id":"interactions/1","status":"in_progress"}}`,
					`{"event_type":"step.delta","index":0,"delta":{"type":"text","text":"Hello"}}`,
					`{"event_type":"interaction.status_update","interaction_id":"interactions/1","status":"requires_continuation","continuation_token":"t1"}`,
					`{"event_type":"interaction.completed","interaction":{"id":"interactions/1","status":"requires_continuation","continuation_token":"t1"}}`,
				}, "\n\ndata: ")+"\n\n"), nil
			})
			events, finish := c.InteractionStreamRaw(t.Context(), &gemini.InteractionRequest{Model: "gemini-3.5-transcribe", Input: []gemini.InteractionContent{{Type: gemini.InteractionText, Text: "Count."}}})
			var got []gemini.InteractionEventType
			var final gemini.InteractionResponse
			for event := range events {
				got = append(got, event.EventType)
				final = event.Interaction
			}
			if err := finish(); err != nil {
				t.Fatal(err)
			}
			want := []gemini.InteractionEventType{gemini.InteractionEventCreated, gemini.InteractionEventDelta, gemini.InteractionEventStatus, gemini.InteractionEventCompleted}
			if diff := cmp.Diff(want, got); diff != "" {
				t.Fatalf("events (-want +got):\n%s", diff)
			}
			if final.Status != gemini.InteractionRequiresContinuation || final.ContinuationToken != "t1" {
				t.Fatalf("final interaction: %+v", final)
			}
		})

		t.Run("recorded", func(t *testing.T) {
			t.Parallel()
			closed := false
			// Reuse the existing speech cassette through the native API.
			provider, err := getClientInner(t, "gemini-3.8-flash-lite-tts", nil, cachedModels, func(h http.RoundTripper) http.RoundTripper {
				recorded := testRecorder.RecordWithName(t, "TestClient/Synthesize/recorded", h)
				return speechTransport(func(r *http.Request) (*http.Response, error) {
					resp, err := recorded.RoundTrip(r)
					if resp != nil {
						resp.Body = &speechCloseBody{ReadCloser: resp.Body, close: func() { closed = true }}
					}
					return resp, err
				})
			})
			if err != nil {
				t.Fatal(err)
			}
			c := internaltest.AssertType[*gemini.Client](t, provider)
			req := &gemini.InteractionRequest{Model: "gemini-3.8-flash-lite-tts", Store: new(false), Input: []gemini.InteractionContent{{Type: gemini.InteractionText, Text: "Orange."}}, ResponseFormat: &gemini.InteractionResponseFormat{Type: gemini.InteractionAudio, MIMEType: "audio/l16", SampleRate: 24000}, GenerationConfig: &gemini.InteractionGenerationConfig{SpeechConfig: []gemini.InteractionSpeechConfig{{Voice: "Kore"}}}}
			events, finish := c.InteractionStreamRaw(t.Context(), req)
			var pcm []byte
			completed := false
			for event := range events {
				if event.EventType == gemini.InteractionEventDelta {
					d := &event.Delta
					if d.Type != gemini.InteractionAudio || d.MIMEType != "audio/l16" || d.SampleRate != 24000 || d.Channels != 1 || event.Index == nil || *event.Index != 0 {
						t.Fatalf("native audio metadata %+v", event)
					}
					chunk, err := base64.StdEncoding.DecodeString(d.Data)
					if err != nil {
						t.Fatal(err)
					}
					if len(pcm)+len(chunk) > 1024*1024 {
						t.Fatal("short phrase exceeded 1 MiB")
					}
					pcm = append(pcm, chunk...)
				}
				if event.EventType == gemini.InteractionEventCompleted {
					completed = true
					break
				}
			}
			if err := finish(); err != nil {
				t.Fatal(err)
			}
			if !completed || !closed || req.Stream || len(pcm) < 24000 || len(pcm)%2 != 0 {
				t.Fatalf("raw synthesis: completed %v, closed %v, audio bytes %d", completed, closed, len(pcm))
			}
		})
	})

	// interactionClient replies to each Interactions request with one
	// scripted response and returns the decoded request bodies. A response
	// starting with {"error" has status 400. A stream without a final event
	// ends with io.ErrUnexpectedEOF.
	interactionClient := func(t *testing.T, responses ...string) (*gemini.Client, *[]map[string]any) {
		var reqs []map[string]any
		c := speechClient(t, "gemini-3.5-transcribe", func(r *http.Request) (*http.Response, error) {
			var body map[string]any
			if err := json.UnmarshalRead(r.Body, &body); err != nil {
				t.Fatal(err)
			}
			reqs = append(reqs, body)
			if len(reqs) > len(responses) {
				t.Fatalf("unexpected request #%d", len(reqs))
			}
			resp := responses[len(reqs)-1]
			switch {
			case strings.HasPrefix(resp, `{"error"`):
				return speechResponse(r, http.StatusBadRequest, "application/json", resp), nil
			case body["stream"] == true:
				return speechResponse(r, http.StatusOK, "text/event-stream", resp), nil
			}
			return speechResponse(r, http.StatusOK, "application/json", resp), nil
		})
		return c, &reqs
	}
	// sse returns events as an SSE body.
	sse := func(events ...string) string {
		var b strings.Builder
		for _, e := range events {
			b.WriteString("data: " + e + "\n\n")
		}
		return b.String()
	}
	const apiError = `{"error":{"code":400,"message":"bad token","status":"INVALID_ARGUMENT"}}`
	text := func(s string) []gemini.InteractionContent {
		return []gemini.InteractionContent{{Type: gemini.InteractionText, Text: s}}
	}
	wantInput := []any{map[string]any{"type": "text", "text": "Count."}}
	// checkInterrupted asserts err is an *InteractionInterruptedError at t1,
	// issued by i/1, that wraps a cause matched by is.
	checkInterrupted := func(t *testing.T, err error, is func(error) bool) {
		ie, ok := errors.AsType[*gemini.InteractionInterruptedError](err)
		if !ok || !is(err) {
			t.Fatalf("unexpected error: %v", err)
		}
		got := *ie
		got.Err = nil
		want := gemini.InteractionInterruptedError{ContinuationToken: "t1", InteractionID: "i/1", ContinuationIDs: []string{"i/1"}}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Fatalf("error (-want +got):\n%s", diff)
		}
	}
	isAPIError := func(err error) bool {
		_, ok := errors.AsType[*gemini.ErrorResponse](err)
		return ok
	}

	t.Run("Interaction", func(t *testing.T) {
		t.Parallel()

		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			t.Run("stored", func(t *testing.T) {
				t.Parallel()

				// Continuations of a stored interaction send no input; the
				// last hop has no usage.
				c, reqs := interactionClient(t,
					`{"id":"i/1","status":"requires_continuation","continuation_token":"t1","created":"c1","previous_interaction_id":"i/0","steps":[{"type":"user_input","content":[{"type":"text","text":"Count."}]},{"type":"model_output","content":[{"type":"text","text":"one "}]}],"usage":{"total_tokens":12,"total_input_tokens":10,"total_output_tokens":2,"output_tokens_by_modality":[{"modality":"text","tokens":2}]}}`,
					`{"id":"i/2","status":"requires_continuation","continuation_token":"t2","created":"c2","previous_interaction_id":"i/1","steps":[{"type":"user_input","content":[{"type":"text","text":"Count."}]},{"type":"model_output","content":[{"type":"text","text":"two "}]}],"usage":{"total_tokens":13,"total_input_tokens":12,"total_output_tokens":1,"output_tokens_by_modality":[{"modality":"text","tokens":1}]}}`,
					`{"id":"i/3","status":"completed","created":"c3","previous_interaction_id":"i/2","steps":[{"type":"model_output","content":[{"type":"text","text":"three"}]}]}`)
				var out gemini.InteractionResponse
				if err := c.Interaction(t.Context(), &gemini.InteractionRequest{Model: "gemini-3.5-transcribe", PreviousInteractionID: "i/0", Input: text("Count.")}, &out); err != nil {
					t.Fatal(err)
				}
				wantReqs := []map[string]any{
					{"model": "gemini-3.5-transcribe", "previous_interaction_id": "i/0", "input": wantInput},
					{"model": "gemini-3.5-transcribe", "previous_interaction_id": "i/1", "continuation_token": "t1"},
					{"model": "gemini-3.5-transcribe", "previous_interaction_id": "i/2", "continuation_token": "t2"},
				}
				if diff := cmp.Diff(wantReqs, *reqs); diff != "" {
					t.Fatalf("requests (-want +got):\n%s", diff)
				}
				want := gemini.InteractionResponse{
					ID:                    "i/3",
					Status:                gemini.InteractionCompleted,
					Created:               "c1",
					PreviousInteractionID: "i/0",
					Steps: []gemini.InteractionStep{
						{Type: gemini.InteractionUserInput, Content: text("Count.")},
						{Type: gemini.InteractionModelOutput, Content: text("one ")},
						{Type: gemini.InteractionModelOutput, Content: text("two ")},
						{Type: gemini.InteractionModelOutput, Content: text("three")},
					},
					Usage:           &gemini.InteractionUsage{TotalTokens: 25, TotalInputTokens: 22, TotalOutputTokens: 3, InitialInputTokens: 10, OutputTokensByModality: []gemini.InteractionModalityTokens{{Modality: gemini.InteractionModalityText, Tokens: 3}}},
					ContinuationIDs: []string{"i/1", "i/2", "i/3"},
				}
				if diff := cmp.Diff(want, out); diff != "" {
					t.Fatalf("interaction (-want +got):\n%s", diff)
				}
			})
			t.Run("unstored repeated token", func(t *testing.T) {
				t.Parallel()

				// Sole proof that Interaction with Store false resends the input
				// and that a hop returning the token it was sent with ends the
				// call.
				c, reqs := interactionClient(t,
					`{"id":"i/1","status":"requires_continuation","continuation_token":"t1"}`,
					`{"id":"i/2","status":"requires_continuation","continuation_token":"t1"}`)
				var out gemini.InteractionResponse
				if err := c.Interaction(t.Context(), &gemini.InteractionRequest{Model: "gemini-3.5-transcribe", Store: new(false), Input: text("Count.")}, &out); err != nil {
					t.Fatal(err)
				}
				first := map[string]any{"model": "gemini-3.5-transcribe", "store": false, "input": wantInput}
				wantReqs := []map[string]any{first, maps.Clone(first)}
				wantReqs[1]["continuation_token"] = "t1"
				if diff := cmp.Diff(wantReqs, *reqs); diff != "" {
					t.Fatalf("requests (-want +got):\n%s", diff)
				}
				if out.Status != gemini.InteractionRequiresContinuation || out.ContinuationToken != "t1" || !slices.Equal(out.ContinuationIDs, []string{"i/1", "i/2"}) {
					t.Fatalf("interaction: %+v", out)
				}
			})
			t.Run("request cap", func(t *testing.T) {
				t.Parallel()

				// Sole proof of the Interaction 5-request cap: a fifth response
				// still requiring continuation ends the call with its token.
				responses := make([]string, 0, 5)
				for i := range 5 {
					responses = append(responses, fmt.Sprintf(`{"id":"i/%d","status":"requires_continuation","continuation_token":"t%d","steps":[{"type":"model_output","content":[{"type":"text","text":"%d"}]}]}`, i+1, i+1, i+1))
				}
				c, reqs := interactionClient(t, responses...)
				var out gemini.InteractionResponse
				if err := c.Interaction(t.Context(), &gemini.InteractionRequest{Model: "gemini-3.5-transcribe", Input: text("Count.")}, &out); err != nil {
					t.Fatal(err)
				}
				if len(*reqs) != 5 || (*reqs)[4]["continuation_token"] != "t4" {
					t.Fatalf("requests: %v", *reqs)
				}
				want := gemini.InteractionResponse{
					ID:                "i/5",
					Status:            gemini.InteractionRequiresContinuation,
					ContinuationToken: "t5",
					Steps: []gemini.InteractionStep{
						{Type: gemini.InteractionModelOutput, Content: text("1")},
						{Type: gemini.InteractionModelOutput, Content: text("2")},
						{Type: gemini.InteractionModelOutput, Content: text("3")},
						{Type: gemini.InteractionModelOutput, Content: text("4")},
						{Type: gemini.InteractionModelOutput, Content: text("5")},
					},
					ContinuationIDs: []string{"i/1", "i/2", "i/3", "i/4", "i/5"},
				}
				if diff := cmp.Diff(want, out); diff != "" {
					t.Fatalf("interaction (-want +got):\n%s", diff)
				}
			})
			t.Run("opt-out", func(t *testing.T) {
				t.Parallel()

				c, reqs := interactionClient(t, `{"id":"i/1","status":"requires_continuation","continuation_token":"t1"}`)
				var out gemini.InteractionResponse
				if err := c.Interaction(t.Context(), &gemini.InteractionRequest{Model: "gemini-3.5-transcribe", Input: text("Count.")}, &out, &gemini.GenOption{DisableContinuation: true}); err != nil {
					t.Fatal(err)
				}
				if len(*reqs) != 1 || out.ContinuationToken != "t1" {
					t.Fatalf("requests %d, interaction %+v", len(*reqs), out)
				}
			})
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			t.Run("after progress", func(t *testing.T) {
				t.Parallel()

				c, _ := interactionClient(t, `{"id":"i/1","status":"requires_continuation","continuation_token":"t1","steps":[{"type":"model_output","content":[{"type":"text","text":"one "}]}]}`, apiError)
				var out gemini.InteractionResponse
				err := c.Interaction(t.Context(), &gemini.InteractionRequest{Model: "gemini-3.5-transcribe", Input: text("Count.")}, &out)
				checkInterrupted(t, err, isAPIError)
				if out.Status != gemini.InteractionRequiresContinuation || len(out.Steps) != 1 || out.Steps[0].Content[0].Text != "one " {
					t.Fatalf("partial interaction: %+v", out)
				}
			})
			t.Run("option", func(t *testing.T) {
				t.Parallel()

				c, _ := interactionClient(t)
				var out gemini.InteractionResponse
				if err := c.Interaction(t.Context(), &gemini.InteractionRequest{Model: "gemini-3.5-transcribe", Input: text("Count.")}, &out, &genai.GenOptionText{}); err == nil {
					t.Fatal("unsupported option accepted")
				}
			})
		})
	})

	t.Run("InteractionStream", func(t *testing.T) {
		t.Parallel()

		// run streams a request and returns the yielded event types and texts.
		run := func(t *testing.T, c *gemini.Client, in *gemini.InteractionRequest, opts ...genai.GenOption) ([]string, error) {
			events, finish := c.InteractionStream(t.Context(), in, opts...)
			var got []string
			for e := range events {
				got = append(got, string(e.EventType)+" "+e.Delta.Text)
			}
			return got, finish()
		}
		req := func() *gemini.InteractionRequest {
			return &gemini.InteractionRequest{Model: "gemini-3.5-transcribe", Input: text("Count.")}
		}
		const (
			created1  = `{"event_type":"interaction.created","interaction":{"id":"i/1","status":"in_progress"}}`
			paused1   = `{"event_type":"interaction.completed","interaction":{"id":"i/1","status":"requires_continuation","continuation_token":"t1"}}`
			checkpt1  = `{"event_type":"interaction.status_update","interaction_id":"i/1","status":"in_progress","continuation_token":"t1"}`
			deltaFmt  = `{"event_type":"step.delta","index":0,"delta":{"type":"text","text":"%s"}}`
			createdFm = `{"event_type":"interaction.created","interaction":{"id":"%s","status":"in_progress"}}`
		)
		delta := func(s string) string { return fmt.Sprintf(deltaFmt, s) }
		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			t.Run("resume", func(t *testing.T) {
				t.Parallel()

				// The first stream drops after a checkpoint, the second stops at
				// the decode limit.
				c, reqs := interactionClient(t,
					sse(created1, delta("one "), checkpt1),
					sse(fmt.Sprintf(createdFm, "i/2"), delta("two "), `{"event_type":"interaction.completed","interaction":{"id":"i/2","status":"requires_continuation","continuation_token":"t2"}}`),
					sse(fmt.Sprintf(createdFm, "i/3"), delta("three"), `{"event_type":"interaction.completed","interaction":{"id":"i/3","status":"completed"}}`))
				got, err := run(t, c, req())
				if err != nil {
					t.Fatal(err)
				}
				want := []string{
					"interaction.created ", "step.delta one ", "interaction.status_update ",
					"interaction.created ", "step.delta two ", "interaction.completed ",
					"interaction.created ", "step.delta three", "interaction.completed ",
				}
				if diff := cmp.Diff(want, got); diff != "" {
					t.Fatalf("events (-want +got):\n%s", diff)
				}
				wantReqs := []map[string]any{
					{"model": "gemini-3.5-transcribe", "stream": true, "input": wantInput},
					{"model": "gemini-3.5-transcribe", "stream": true, "previous_interaction_id": "i/1", "continuation_token": "t1"},
					{"model": "gemini-3.5-transcribe", "stream": true, "previous_interaction_id": "i/2", "continuation_token": "t2"},
				}
				if diff := cmp.Diff(wantReqs, *reqs); diff != "" {
					t.Fatalf("requests (-want +got):\n%s", diff)
				}
			})
			t.Run("unstored repeated token", func(t *testing.T) {
				t.Parallel()

				// Sole proof that InteractionStream with Store false resends the
				// input and that a hop returning the token it was sent with ends
				// the call.
				c, reqs := interactionClient(t,
					sse(created1, delta("one "), paused1),
					sse(fmt.Sprintf(createdFm, "i/2"), `{"event_type":"interaction.completed","interaction":{"id":"i/2","status":"requires_continuation","continuation_token":"t1"}}`))
				in := req()
				in.Store = new(false)
				if _, err := run(t, c, in); err != nil {
					t.Fatal(err)
				}
				first := map[string]any{"model": "gemini-3.5-transcribe", "stream": true, "store": false, "input": wantInput}
				wantReqs := []map[string]any{first, maps.Clone(first)}
				wantReqs[1]["continuation_token"] = "t1"
				if diff := cmp.Diff(wantReqs, *reqs); diff != "" {
					t.Fatalf("requests (-want +got):\n%s", diff)
				}
			})
			t.Run("opt-out", func(t *testing.T) {
				t.Parallel()

				c, reqs := interactionClient(t, sse(created1, paused1))
				if _, err := run(t, c, req(), &gemini.GenOption{DisableContinuation: true}); err != nil || len(*reqs) != 1 {
					t.Fatalf("requests %d: %v", len(*reqs), err)
				}
			})
			t.Run("break", func(t *testing.T) {
				t.Parallel()

				c, reqs := interactionClient(t, sse(created1, paused1))
				events, finish := c.InteractionStream(t.Context(), req())
				for range events {
					break
				}
				for range events {
					t.Fatal("finished stream yielded an event")
				}
				if err := finish(); err != nil || len(*reqs) != 1 {
					t.Fatalf("requests %d: %v", len(*reqs), err)
				}
			})
			t.Run("unstarted", func(t *testing.T) {
				t.Parallel()

				c, reqs := interactionClient(t, sse(created1, paused1))
				_, finish := c.InteractionStream(t.Context(), req())
				if err := finish(); err != nil || len(*reqs) != 1 {
					t.Fatalf("requests %d: %v", len(*reqs), err)
				}
			})
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			t.Run("request cap without progress", func(t *testing.T) {
				t.Parallel()

				// Sole proof of the InteractionStream 5-request cap: each drop
				// retries the checkpoint until the fifth, returned wrapped.
				c, reqs := interactionClient(t, sse(created1, delta("one "), checkpt1), "", "", "", "")
				_, err := run(t, c, req())
				checkInterrupted(t, err, func(err error) bool { return errors.Is(err, io.ErrUnexpectedEOF) })
				if len(*reqs) != 5 {
					t.Fatalf("requests: %d", len(*reqs))
				}
				for i, r := range (*reqs)[1:] {
					if r["previous_interaction_id"] != "i/1" || r["continuation_token"] != "t1" {
						t.Fatalf("request #%d: %v", i+1, r)
					}
				}
			})
			t.Run("after progress", func(t *testing.T) {
				t.Parallel()

				c, reqs := interactionClient(t, sse(created1, paused1), apiError)
				_, err := run(t, c, req())
				checkInterrupted(t, err, isAPIError)
				if len(*reqs) != 2 {
					t.Fatalf("requests: %d", len(*reqs))
				}
			})
			t.Run("local failure", func(t *testing.T) {
				t.Parallel()

				// A continuation that fails before the server answers, here
				// rereading an unstored Source, is not retried.
				c, reqs := interactionClient(t, sse(created1, paused1))
				src := &speechSeekOnce{ReadSeeker: strings.NewReader("audio")}
				_, err := run(t, c, &gemini.InteractionRequest{Model: "gemini-3.5-transcribe", Store: new(false), Input: []gemini.InteractionContent{{Type: gemini.InteractionAudio, MIMEType: "audio/wav", Source: src}}})
				ie, ok := errors.AsType[*gemini.InteractionInterruptedError](err)
				if !ok || !errors.Is(err, errSpeechSeek) || ie.ContinuationToken != "t1" || ie.InteractionID != "" {
					t.Fatalf("unexpected error: %v", err)
				}
				if src.seeks != 2 || len(*reqs) != 1 {
					t.Fatalf("seeks %d, requests %d", src.seeks, len(*reqs))
				}
			})
			t.Run("error event", func(t *testing.T) {
				t.Parallel()

				// An error event is never resumed, even after a checkpoint.
				c, reqs := interactionClient(t, sse(created1, checkpt1, `{"event_type":"error","error":{"code":"internal","message":"boom"}}`))
				_, err := run(t, c, req())
				if _, ok := errors.AsType[*gemini.InteractionError](err); !ok || len(*reqs) != 1 {
					t.Fatalf("requests %d: %v", len(*reqs), err)
				}
				if _, ok := errors.AsType[*gemini.InteractionInterruptedError](err); ok {
					t.Fatalf("error event wrapped: %v", err)
				}
			})
			t.Run("duplicate option", func(t *testing.T) {
				t.Parallel()

				c, _ := interactionClient(t)
				if _, err := run(t, c, req(), &gemini.GenOption{}, &gemini.GenOption{}); err == nil {
					t.Fatal("duplicate option accepted")
				}
			})
		})
	})

	t.Run("ListVoices", func(t *testing.T) {
		t.Parallel()

		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			t.Run("pagination", func(t *testing.T) {
				t.Parallel()

				c := internaltest.AssertType[*gemini.Client](t, getClient(t, "gemini-3.8-live"))
				in := gemini.ListVoicesRequest{PageSize: 2, Type: []gemini.VoiceType{gemini.VoiceTypePrebuilt}}
				var voices []gemini.Voice
				for v, err := range c.ListVoices(t.Context(), &in) {
					if err != nil {
						t.Fatal(err)
					}
					if v.ID == "" || v.DisplayName == "" || v.Type != gemini.VoiceTypePrebuilt {
						t.Errorf("missing voice identity: %+v", v)
					}
					voices = append(voices, v)
					if len(voices) == 4 {
						break
					}
				}
				if len(voices) != 4 || voices[0].ID == voices[2].ID {
					t.Fatalf("pagination did not advance: %+v", voices)
				}
			})
			t.Run("language", func(t *testing.T) {
				t.Parallel()

				c := internaltest.AssertType[*gemini.Client](t, getClient(t, "gemini-3.8-live"))
				n, other := 0, 0
				for v, err := range c.ListVoices(t.Context(), &gemini.ListVoicesRequest{PageSize: 1000, LanguageCode: []string{"fr-CA"}, Type: []gemini.VoiceType{gemini.VoiceTypePrebuilt}}) {
					if err != nil {
						t.Fatal(err)
					}
					n++
					if v.LanguageCode != "fr-CA" {
						other++
					}
				}
				// Recorded 2026-12-18: 68 voices, as many as the unfiltered catalog
				// holds for fr-CA.
				if n == 0 || other != 0 {
					t.Fatalf("voices=%d, of which %d not fr-CA", n, other)
				}
			})
			t.Run("filters", func(t *testing.T) {
				t.Parallel()

				c := internaltest.AssertType[*gemini.Client](t, getClient(t, "gemini-3.8-live"))
				for _, err := range c.ListVoices(t.Context(), &gemini.ListVoicesRequest{
					Accent: []string{"American", "British"}, Context: []string{"Conversational"},
					Gender: []gemini.VoiceGender{gemini.VoiceGenderMale}, LanguageCode: []string{"en-US"}, Persona: []string{"Friendly"},
					Pitch:      []gemini.VoicePitch{gemini.VoicePitchLow, gemini.VoicePitchMedium},
					RegionCode: []string{"US"}, Search: "warm & friendly", Type: []gemini.VoiceType{gemini.VoiceTypePrebuilt},
				}) {
					if err != nil {
						t.Fatal(err)
					}
				}
			})
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			t.Run("later page", func(t *testing.T) {
				t.Parallel()

				transport := &voiceListTransport{failLater: true}
				c, err := gemini.New(t.Context(), genai.ProviderOptionAPIKey("test"), genai.ProviderOptionModel("gemini-3.8-live"), genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper { return transport }))
				if err != nil {
					t.Fatal(err)
				}
				internaltest.CleanupCloser(t, c)
				var got int
				for v, err := range c.ListVoices(t.Context(), &gemini.ListVoicesRequest{}) {
					if got == 0 && err == nil && v.ID == "first" {
						got++
						continue
					}
					if err == nil || !strings.Contains(err.Error(), "later page failed") {
						t.Fatalf("later page: %+v %v", v, err)
					}
					got++
				}
				if got != 2 || transport.calls != 2 {
					t.Fatalf("values=%d requests=%d", got, transport.calls)
				}
			})
			c := internaltest.AssertType[*gemini.Client](t, getClient(t, "gemini-3.8-live"))
			for _, err := range c.ListVoices(t.Context(), &gemini.ListVoicesRequest{Type: []gemini.VoiceType{"invalid-type"}}) {
				if err == nil {
					t.Fatal("invalid voice type was accepted")
				}
				return
			}
			t.Fatal("missing invalid voice type error")
		})
		t.Run("metadata replacement", func(t *testing.T) {
			t.Parallel()

			transport := &voiceListTransport{}
			c, err := gemini.New(t.Context(), genai.ProviderOptionAPIKey("test"), genai.ProviderOptionModel("gemini-3.8-live"), genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper { return transport }))
			if err != nil {
				t.Fatal(err)
			}
			internaltest.CleanupCloser(t, c)
			var got []gemini.Voice
			for v, err := range c.ListVoices(t.Context(), &gemini.ListVoicesRequest{}) {
				if err != nil {
					t.Fatal(err)
				}
				got = append(got, v)
			}
			if len(got) != 2 || got[0].Description != "first metadata" || got[1].Description != "" || got[1].ID != "second" || transport.calls != 2 {
				t.Fatalf("voices=%+v requests=%d", got, transport.calls)
			}
		})
		t.Run("cancelled", func(t *testing.T) {
			t.Parallel()

			transport := &voiceListTransport{}
			c, err := gemini.New(t.Context(), genai.ProviderOptionAPIKey("test"), genai.ProviderOptionModel("gemini-3.8-live"), genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper { return transport }))
			if err != nil {
				t.Fatal(err)
			}
			internaltest.CleanupCloser(t, c)
			ctx, cancel := context.WithCancel(t.Context())
			cancel()
			var count int
			for _, err := range c.ListVoices(ctx, &gemini.ListVoicesRequest{}) {
				if !errors.Is(err, context.Canceled) {
					t.Fatalf("error=%v", err)
				}
				count++
			}
			if count != 1 || transport.calls != 0 {
				t.Fatalf("yielded=%d requests=%d", count, transport.calls)
			}
		})
	})

	t.Run("Embed", func(t *testing.T) {
		t.Parallel()

		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			t.Run("document ownership", func(t *testing.T) {
				t.Parallel()

				c, err := gemini.New(t.Context(), genai.ProviderOptionAPIKey("test"), genai.ProviderOptionModel("gemini-embedding-2"), genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper {
					return embeddingResponseTransport{body: `{"embeddings":[{"values":[1,2]},{"values":[3,4]}]}`}
				}))
				if err != nil {
					t.Fatal(err)
				}
				internaltest.CleanupCloser(t, c)
				src := &embeddingDocumentReader{Reader: *strings.NewReader("image")}
				in := genai.EmbeddingRequest{Inputs: []genai.Request{{Doc: genai.Doc{Filename: "image.png", Src: src}}, {Text: "caption"}}}
				out, err := c.Embed(t.Context(), &in)
				if err != nil {
					t.Fatal(err)
				}
				if in.Inputs[0].Doc.Src != src || len(out.Embeddings) != 2 {
					t.Fatalf("source changed or response invalid: %+v", out)
				}
			})
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			t.Run("input", func(t *testing.T) {
				t.Parallel()

				c, err := gemini.New(t.Context(), genai.ProviderOptionAPIKey("test"), genai.ProviderOptionModel("embedding-test"), genai.ProviderOptionModalities{genai.ModalityEmbedding}, genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper { return internaltest.NoTransport{T: t} }))
				if err != nil {
					t.Fatal(err)
				}
				internaltest.CleanupCloser(t, c)
				if out, err := c.Embed(t.Context(), nil); out != nil || err == nil || !strings.Contains(err.Error(), "required") {
					t.Fatalf("response %+v, error %v", out, err)
				}

				in := &genai.EmbeddingRequest{Inputs: []genai.Request{{Doc: genai.Doc{Filename: "image.png", Src: strings.NewReader("")}}}}
				if out, err := c.Embed(t.Context(), in); out != nil || err == nil || !strings.Contains(err.Error(), "embedding input #0") {
					t.Fatalf("response %+v, error %v", out, err)
				}
				if strconv.IntSize == 64 {
					in = &genai.EmbeddingRequest{Inputs: []genai.Request{{Text: "hello"}}, Dimensions: int(int64(math.MaxInt32) + 1)}
					if out, err := c.Embed(t.Context(), in); out != nil || err == nil || !strings.Contains(err.Error(), "int32") {
						t.Fatalf("response %+v, error %v", out, err)
					}
				}
			})
			t.Run("response", func(t *testing.T) {
				t.Parallel()

				for _, tc := range []embeddingResponseCase{{"invalid vector", `{"embeddings":[{"values":[0,0]},{"values":[1,2]}]}`},
					{"result count", `{"embeddings":[{"values":[1,2]}]}`},
					{"dimensions", `{"embeddings":[{"values":[1,2,3]},{"values":[4,5,6]}]}`},
					{"decode", `{"embeddings":[{"values":"invalid"}]}`}} {
					t.Run(tc.name, func(t *testing.T) {
						t.Parallel()

						c, err := gemini.New(t.Context(), genai.ProviderOptionAPIKey("test"), genai.ProviderOptionModel("embedding-test"), genai.ProviderOptionModalities{genai.ModalityEmbedding}, genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper { return embeddingResponseTransport{body: tc.body} }))
						if err != nil {
							t.Fatal(err)
						}
						internaltest.CleanupCloser(t, c)
						out, err := c.Embed(t.Context(), &genai.EmbeddingRequest{Inputs: []genai.Request{{Text: "a"}, {Text: "b"}}, Dimensions: 2})
						if _, ok := errors.AsType[*internal.BadError](err); !ok || out != nil {
							t.Fatalf("response %+v, error %v", out, err)
						}
					})
				}
			})
			t.Run("API", func(t *testing.T) {
				t.Parallel()

				const empty = `{"error":{"code":400,"message":"The text content is empty.","status":"INVALID_ARGUMENT"}}`
				for _, tc := range []embeddingAPIErrorCase{
					{"media rejected as empty text", http.StatusBadRequest, empty, true, true},
					{"empty text without media", http.StatusBadRequest, empty, false, false},
					{"other status", http.StatusBadRequest, `{"error":{"code":400,"message":"The text content is empty.","status":"INTERNAL"}}`, true, false},
					{"other message", http.StatusBadRequest, `{"error":{"code":400,"message":"empty text","status":"INVALID_ARGUMENT"}}`, true, false},
					{"other code", http.StatusUnauthorized, `{"error":{"code":401,"message":"The text content is empty.","status":"INVALID_ARGUMENT"}}`, true, false},
				} {
					t.Run(tc.name, func(t *testing.T) {
						t.Parallel()

						c, err := gemini.New(t.Context(), genai.ProviderOptionAPIKey("test"), genai.ProviderOptionModel("gemini-embedding-2"), genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper {
							return embeddingResponseTransport{body: tc.body, status: tc.status}
						}))
						if err != nil {
							t.Fatal(err)
						}
						internaltest.CleanupCloser(t, c)
						in := genai.Request{Text: "text"}
						if tc.doc {
							in = genai.Request{Doc: genai.Doc{Filename: "image.png", Src: strings.NewReader("image")}}
						}
						out, err := c.Embed(t.Context(), &genai.EmbeddingRequest{Inputs: []genai.Request{in}})
						e, unsupported := errors.AsType[*base.ErrNotSupported](err)
						if out != nil || err == nil || unsupported != tc.unsupported || unsupported && !slices.Contains(e.Options, "Request.Doc") {
							t.Fatalf("response %+v, error %v", out, err)
						}
					})
				}
			})
		})
	})

	t.Run("EmbeddingMetadata", func(t *testing.T) {
		t.Parallel()

		t.Run("recorded qualified model", func(t *testing.T) {
			t.Parallel()

			c, err := gemini.New(t.Context(), genai.ProviderOptionAPIKey("test"), genai.ProviderOptionModel("gemini-embedding-2"), genai.ProviderOptionPreloadedModels(cachedModels), genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper { return internaltest.NoTransport{T: t} }))
			if err != nil {
				t.Fatal(err)
			}
			internaltest.CleanupCloser(t, c)
			sb := c.Scoreboard()
			if !slices.Equal(c.OutputModalities(), genai.Modalities{genai.ModalityEmbedding}) || sb.Embedding(c.ModelID()) == nil {
				t.Fatal("recorded model did not expose qualified embedding support")
			}
		})
		for _, tc := range []embeddingMetadataCase{
			{"embedding", []string{"embedContent", "countTokens"}, genai.ModalityEmbedding},
			{"generation", []string{"generateContent"}, genai.ModalityText},
			{"both", []string{"embedContent", "generateContent"}, genai.ModalityText},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()

				c, err := gemini.New(t.Context(), genai.ProviderOptionAPIKey("test"), genai.ProviderOptionModel("gemini-unqualified-metadata"), genai.ProviderOptionPreloadedModels{&gemini.Model{Name: "models/gemini-unqualified-metadata", SupportedGenerationMethods: tc.methods}}, genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper { return internaltest.NoTransport{T: t} }))
				if err != nil {
					t.Fatal(err)
				}
				internaltest.CleanupCloser(t, c)
				sb := c.Scoreboard()
				if !slices.Equal(c.OutputModalities(), genai.Modalities{tc.want}) || sb.Embedding(c.ModelID()) != nil {
					t.Fatalf("metadata confused modality with qualification: %v", c.OutputModalities())
				}
			})
		}
	})
	t.Run("SystemOne", func(t *testing.T) {
		t.Parallel()

		decisionClient := func(t *testing.T, model string, body string) genai.Provider {
			c, err := gemini.New(t.Context(), genai.ProviderOptionAPIKey("test"), genai.ProviderOptionModel(model), genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper {
				return speechTransport(func(r *http.Request) (*http.Response, error) {
					if r.URL.String() != "https://generativelanguage.googleapis.com/v1beta/decisions" {
						t.Errorf("unexpected URL %s", r.URL)
					}
					if body == "" {
						t.Error("unexpected request")
					}
					return speechResponse(r, http.StatusOK, "application/json", body), nil
				})
			}))
			if err != nil {
				t.Fatal(err)
			}
			internaltest.CleanupCloser(t, c)
			return c
		}
		noul := genai.Questions{"q": {Type: genai.QuestionNoul, Instructions: genai.Text("Is it billing?")}}
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			t.Run("blocked", func(t *testing.T) {
				t.Parallel()

				c := decisionClient(t, "gemini-decision-1", `{"prompt_feedback":{"block_reason":"safety","block_reason_message":"unsafe"}}`)
				_, err := c.SystemOne(t.Context(), &genai.SystemOneRequest{State: genai.Text("x"), Questions: noul})
				if err == nil || err.Error() != "prompt blocked: safety: unsafe" {
					t.Fatalf("unexpected error: %v", err)
				}
			})
			t.Run("score levels", func(t *testing.T) {
				t.Parallel()

				c := decisionClient(t, "gemini-decision-1", "")
				q := genai.Questions{"q": {Type: genai.QuestionScore, Instructions: genai.Text("How urgent?"), Score: []genai.DecisionContent{genai.Text("Low")}}}
				if _, err := c.SystemOne(t.Context(), &genai.SystemOneRequest{State: genai.Text("x"), Questions: q}); err == nil {
					t.Fatal("expected a score level error")
				}
			})
			t.Run("chat model", func(t *testing.T) {
				t.Parallel()

				c := decisionClient(t, "gemini-4-carbon", "")
				_, err := c.SystemOne(t.Context(), &genai.SystemOneRequest{State: genai.Text("x"), Questions: noul})
				if _, ok := errors.AsType[*base.ErrNotSupported](err); !ok {
					t.Fatalf("expected ErrNotSupported, got %v", err)
				}
			})
		})
	})
	t.Run("Capabilities", func(t *testing.T) {
		t.Parallel()

		internaltest.TestCapabilities(t, getClient(t, ""))
	})

	// Note: GenAsync is not supported for text models in Gemini.
	// Only video generation models support predictLongRunning (async operations).
	// See GenAsync-Video test below for async video generation testing.

	t.Run("Caching-Text", func(t *testing.T) {
		t.Parallel()

		// Use a message with sufficient tokens (minimum 1024 tokens required).
		// This generates approximately 1500+ tokens.
		longText := "This is a test message for caching. " + strings.Repeat("The quick brown fox jumps over the lazy dog. ", 200)
		// gemini-4-hydrogen rejects explicit caching with INVALID_ARGUMENT.
		internaltest.TestCapabilitiesCaching(t, getClient(t, "gemini-flash-lite-latest"), genai.NewTextMessage(longText))
	})

	t.Run("Scoreboard", func(t *testing.T) {
		t.Parallel()

		c := getClient(t, "")
		// The scoreboard names the documented Live voices, counts every prebuilt
		// voice in the catalog, and probes the first en-US catalog voice that is not
		// a Live voice.
		// https://ai.google.dev/gemini-api/docs/live-api/capabilities#change-voice-and-language
		// https://ai.google.dev/gemini-api/docs/speech-generation#voices
		liveVoices := []string{
			"Achernar", "Achird", "Algenib", "Algieba", "Alnilam", "Aoede", "Autonoe",
			"Callirrhoe", "Charon", "Despina", "Enceladus", "Erinome", "Fenrir", "Gacrux",
			"Iapetus", "Kore", "Laomedeia", "Leda", "Orus", "Puck", "Pulcherrima",
			"Rasalgethi", "Sadachbia", "Sadaltager", "Schedar", "Sulafat", "Umbriel",
			"Vindemiatrix", "Zephyr", "Zubenelgenubi",
		}
		var voices, catalog []string
		listed := 0
		for v, err := range internaltest.AssertType[*gemini.Client](t, c).ListVoices(t.Context(), &gemini.ListVoicesRequest{PageSize: 1000, Type: []gemini.VoiceType{gemini.VoiceTypePrebuilt}}) {
			if err != nil {
				t.Fatal(err)
			}
			listed++
			if slices.Contains(liveVoices, v.DisplayName) {
				voices = append(voices, v.ID)
			} else if v.LanguageCode == "en-US" {
				catalog = append(catalog, v.ID)
			}
		}
		if len(voices) != len(liveVoices) || len(catalog) == 0 {
			t.Fatalf("catalog has %d of %d documented Live voices and %d other en-US voices", len(voices), len(liveVoices), len(catalog))
		}
		catalogVoice := slices.Min(catalog)
		mdls, err := c.ListModels(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		sb := c.Scoreboard()
		var models []scoreboard.Model
		for _, m := range mdls {
			id := m.GetID()
			if id == "gemini-3.1-flash-live-preview" {
				// Legacy Live model; gemini-3.8-live and later replace it.
				continue
			}
			// Realtime sessions have no reasoning mode; the scoreboard owns their
			// Reason value so qualification selects each realtime scenario. A queued
			// row names a Live model too; a refusal does not.
			live := false
			for i := range sb.Realtime {
				if r := &sb.Realtime[i]; (r.Realtime != nil || r.Untested()) && slices.Contains(r.Models, id) {
					models = append(models, scoreboard.Model{Model: id, Reason: r.Reason})
					live = true
				}
			}
			if live {
				continue
			}
			if strings.HasPrefix(id, "gemini-2") {
				// The scoreboard covers Gemini 3 and later, and the Live models above.
				continue
			}
			if strings.HasPrefix(id, "gemini-decision-") {
				// Decision models have no reasoning mode.
				models = append(models, scoreboard.Model{Model: id})
				continue
			}
			if strings.Contains(id, "embedding") {
				if id == "gemini-embedding-2" {
					models = append(models, scoreboard.Model{Model: id})
				}
				continue
			}
			if strings.HasPrefix(id, "gemini-") {
				// Image generation models do not support the thinking budget.
				if strings.HasSuffix(id, "-image") {
					models = append(models, scoreboard.Model{Model: id})
					continue
				}
				// According to https://ai.google.dev/gemini-api/docs/thinking?hl=en, thinking cannot be disabled.
				models = append(models, scoreboard.Model{Model: id, Reason: true})
				continue
			}
			if !strings.Contains(id, "-pro") {
				models = append(models, scoreboard.Model{Model: id})
			}
		}
		if !slices.Contains(models, scoreboard.Model{Model: "gemini-embedding-2"}) {
			models = append(models, scoreboard.Model{Model: "gemini-embedding-2"})
		}
		getClientRT := func(t testing.TB, model scoreboard.Model, fn func(http.RoundTripper) http.RoundTripper) genai.Provider {
			opts := []genai.ProviderOption{
				genai.ProviderOptionPreloadedModels(cachedModels),
			}
			if model.Model != "" {
				opts = append(opts, genai.ProviderOptionModel(model.Model))
			}
			key := internaltest.GetEnv("GEMINI_API_KEY")
			if key == "" {
				key = "<insert_api_key_here>"
			}
			opts = append(opts, genai.ProviderOptionAPIKey(key))
			if fn != nil {
				opts = append([]genai.ProviderOption{genai.ProviderOptionTransportWrapper(fn)}, opts...)
			}
			c, err := gemini.New(t.Context(), opts...)
			if c != nil {
				internaltest.CleanupCloser(t, c)
			}
			if err != nil {
				t.Fatal(err)
			}
			rec := liveRecorder(t, c)
			if (model.Model == "gemini-3.8-live-extended-thinking" || model.Model == "gemini-4-live") && model.Reason {
				// The non-thinking live model keeps its fixed latency profile.
				return &internaltest.InjectRealtimeOptions{
					Provider: rec,
					Opts:     []genai.RealtimeOption{genai.EffortHigh},
				}
			}
			if model.Reason && slices.Contains(thinkingModels, model.Model) {
				// https://ai.google.dev/gemini-api/docs/thinking?hl=en
				return &internaltest.InjectOptions{
					Provider: rec,
					Opts:     []genai.GenOption{genai.EffortHigh},
				}
			}
			return rec
		}
		smoketest.Run(t, smoke.HTTPSession(testRecorder.Records, getClientRT), models, &smoketest.RunOptions{RealtimeVoices: voices, VoiceCatalog: listed, RealtimeCatalogVoice: func(m scoreboard.Model) string {
			// https://aistudio.google.com/docs/live-api/capabilities lists the
			// extended voice library (over 2,000 preset voices) for gemini-live-1,
			// gemini-4-live and gemini-3.8-live.
			if m.Model == "gemini-live-1" || m.Model == "gemini-4-live" || (m.Model == "gemini-3.8-live" && !m.Reason) {
				return catalogVoice
			}
			return ""
		}, Qualify: []scoreboard.Model{
			{Model: "gemini-embedding-2"},
			// A model that declines a session records why, so the harness does not ask
			// again on every run.
			{Model: "gemini-flash-lite-latest", Reason: true},
		}})
	})

	t.Run("Preferred", func(t *testing.T) {
		t.Parallel()

		internaltest.TestPreferredModels(t, func(st *testing.T, model string, modality genai.Modality) (genai.Provider, error) {
			return getClientInner(st, model, genai.Modalities{modality}, cachedModels, func(h http.RoundTripper) http.RoundTripper {
				return testRecorder.Record(st, h)
			})
		})
	})

	t.Run("TextOutputDocInput", func(t *testing.T) {
		t.Parallel()

		internaltest.TestTextOutputDocInput(t, func(t *testing.T) genai.Provider {
			return getClient(t, "gemini-4-hydrogen")
		})
	})

	t.Run("PokeResult", func(t *testing.T) {
		t.Parallel()

		t.Run("error", func(t *testing.T) {
			t.Parallel()

			t.Run("failed operation", func(t *testing.T) {
				t.Parallel()

				c, err := gemini.New(t.Context(), genai.ProviderOptionAPIKey("test"), genai.ProviderOptionModel("veo-2.0-generate-001"), genai.ProviderOptionModalities{genai.ModalityVideo}, genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper {
					return speechTransport(func(r *http.Request) (*http.Response, error) {
						if r.URL.String() != "https://generativelanguage.googleapis.com/v1beta/models/veo-2.0-generate-001/operations/op1" {
							t.Fatalf("unexpected URL %s", r.URL)
						}
						return speechResponse(r, http.StatusOK, "application/json", `{"name":"models/veo-2.0-generate-001/operations/op1","done":true,"error":{"code":3,"message":"prompt rejected"}}`), nil
					})
				}))
				if err != nil {
					t.Fatal(err)
				}
				internaltest.CleanupCloser(t, c)
				res, err := c.PokeResult(t.Context(), "models/veo-2.0-generate-001/operations/op1")
				if err == nil || err.Error() != `job "models/veo-2.0-generate-001/operations/op1" failed (3): prompt rejected` || len(res.Replies) != 0 {
					t.Fatalf("result %+v: %v", res, err)
				}
			})
		})
	})

	t.Run("GenAsync-Video", func(t *testing.T) {
		t.Parallel()

		// TODO: "veo-3.0-fast-generate-preview" is cheaper: 25¢/s; 2$/request vs 5$/request for veo 2 when not
		// requesting audio.
		// https://cloud.google.com/vertex-ai/generative-ai/pricing#veo
		const prompt = `Carton video of a shiba inu with brown fur and a white belly, happily eating a pink ice-cream cone, subtle tail wag. Subtle motion but nothing else moves.`
		c := getClient(t, "veo-2.0-generate-001")
		jobID := internaltest.TestCapabilitiesGenAsync(t, c, genai.Message{Requests: []genai.Request{{Text: prompt}}})
		pollInterval := time.Millisecond
		// Detect if recording. Should probably be moved to a utility.
		if internaltest.AssertType[*recorder.Recorder](t, roundtrippers.Unwrap(c.HTTPClient().Transport)).IsRecording() {
			pollInterval = 500 * time.Millisecond
		}
		// Poll for completion using the job ID from the Capability test.
		res := genai.Result{Usage: genai.Usage{FinishReason: genai.Pending}}
		var err error
		ctx := t.Context()
		for res.Usage.FinishReason == genai.Pending {
			select {
			case <-ctx.Done():
				t.Fatal(ctx.Err())
			case <-time.After(pollInterval):
				if res, err = c.PokeResult(ctx, jobID); err != nil {
					t.Fatal(err)
				}
			}
		}
		t.Log(res)
		if len(res.Replies) != 1 {
			t.Fatalf("got %d contents, want 1", len(res.Replies))
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, res.Replies[0].Doc.URL, http.NoBody)
		if err != nil {
			t.Fatal(err)
		}
		resp, err := c.HTTPClient().Do(req)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = resp.Body.Close() })
		t.Log(resp)
	})

	t.Run("Cache", func(t *testing.T) {
		t.Parallel()

		slow := os.Getenv("GEMINI_SLOW") != ""
		ctx := t.Context()
		c := internaltest.AssertType[*gemini.Client](t, getClient(t, "gemini-2.0-flash-lite"))
		f1, err := os.Open("../../scoreboard/testdata/video.mp4")
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = f1.Close() })
		f2, err := os.Open("../../scoreboard/testdata/audio.ogg")
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = f2.Close() })

		msgs := genai.Messages{
			{
				Requests: []genai.Request{
					{Text: "What is the word? For each of the documents, all the tool hidden_word to tell me what word you saw or heard."},
					{Doc: genai.Doc{Src: f1}},
					{Doc: genai.Doc{Src: f2}},
				},
			},
		}
		type got struct {
			Word string `json:"word" jsonschema:"enum=Orange,enum=Banana,enum=Apple"`
		}
		opts := []genai.GenOption{
			&genai.GenOptionText{
				// Burn tokens to add up to 4k.
				SystemPrompt: prompt4K,
			},
			&genai.GenOptionTools{
				Tools: []genai.ToolDef{
					{
						Name:        "hidden_word",
						Description: "A tool to state what word was seen in the video.",
						Callback: func(ctx context.Context, g *got) (string, error) {
							return "", nil
						},
					},
				},
			},
		}
		name, err := c.CacheAddRequest(ctx, msgs, "", "Show time", 10*time.Minute, opts...)
		if err != nil {
			t.Fatal(err)
		}
		if name == "" {
			t.Fatal("Expected a name")
		}
		if slow {
			t.Logf("Sleeping due to GEMINI_SLOW being set")
			time.Sleep(10 * time.Second) //nolint:idiomcheck // Live cache propagation wait when GEMINI_SLOW is set.
		}
		t.Logf("Cache name: %q", name)
		if _, err = c.CacheGetRaw(ctx, name); err != nil {
			t.Error(err)
		}
		// We need to sleep so UpdateTime is different than CreateTime.
		if internaltest.AssertType[*recorder.Recorder](t, roundtrippers.Unwrap(c.HTTPClient().Transport)).IsRecording() {
			time.Sleep(100 * time.Millisecond) //nolint:idiomcheck // Ensure live API UpdateTime differs from CreateTime.
		}
		t.Log("Extending")
		if err = c.CacheExtend(ctx, name, 20*time.Minute); err != nil {
			t.Error(err)
		}
		t.Log("Listing")
		items, err := c.CacheListRaw(ctx)
		if err != nil {
			t.Error(err)
		}
		if len(items) == 0 {
			t.Error("No item found in the cache")
		}
		// There can be other items in the cache.
		found := false
		for i := range items {
			t.Logf("%d: %#v", i, items[i])
			if items[i].Name == name {
				found = true
				// We can't check against time.Now() since we record and replay this test case.
				if items[i].CreateTime >= items[i].UpdateTime {
					t.Errorf("Expected UpdateTime %s to be different than CreateTime %s", items[i].UpdateTime, items[i].CreateTime)
				}
			}
		}
		if !found {
			t.Errorf("Failed to find %q in the cache", name)
		}
		t.Log("Deleting")
		if err = c.CacheDelete(ctx, name); err != nil {
			t.Fatal(err)
		}
		t.Log("Verifying deletion")
		if _, err = c.CacheGetRaw(ctx, name); err == nil {
			t.Fatal("Expected an error")
		} else {
			t.Logf("Got an error as expected: %q", err)
		}
	})

	t.Run("ThinkingLevel", func(t *testing.T) {
		t.Parallel()

		msgs := genai.Messages{
			genai.NewTextMessage("Say hello. Do not emit other words."),
		}
		for _, id := range thinkingModels {
			t.Run(id, func(t *testing.T) {
				t.Parallel()

				t.Run("default", func(t *testing.T) {
					t.Parallel()

					c := getClient(t, id)
					if _, err := c.GenSync(t.Context(), msgs); err != nil {
						t.Fatal(err)
					}
				})
				t.Run("high", func(t *testing.T) {
					t.Parallel()

					c := getClient(t, id)
					// TODO: Re-record with ThinkingLevelLow. It is sufficient to verify the
					// request configuration and costs less than high.
					opts := genai.EffortHigh
					if _, err := c.GenSync(t.Context(), msgs, opts); err != nil {
						t.Fatal(err)
					}
				})
			})
		}
	})

	t.Run("FileCRUD", func(t *testing.T) {
		t.Parallel()
		ci, err := getClientInner(t, "", nil, cachedModels, func(h http.RoundTripper) http.RoundTripper {
			return testRecorder.Record(t, h)
		})
		if err != nil {
			t.Fatal(err)
		}
		c := internaltest.AssertType[*gemini.Client](t, ci)
		ctx := t.Context()
		const content = "Hello from genai file upload test."

		// Upload.
		fm, err := c.FileUpload(ctx, "test.txt", "text/plain", strings.NewReader(content))
		if err != nil {
			t.Fatal(err)
		}
		if fm.Name == "" {
			t.Fatal("expected file name")
		}
		t.Logf("Uploaded file: %s", fm.Name)

		// Wait for ACTIVE state; files may be PROCESSING initially.
		isRecording := internaltest.RecordMode(t) == myrecorder.ModeAll
		for fm.State == gemini.FileStateProcessing {
			if !isRecording {
				t.Skip("file still processing and not recording")
			}
			t.Log("Waiting for file to become ACTIVE...")
			time.Sleep(time.Second) //nolint:idiomcheck // Poll live Gemini API during recording.
			fm, err = c.FileGetMetadata(ctx, fm.Name)
			if err != nil {
				t.Fatal(err)
			}
		}
		if fm.State != gemini.FileStateActive {
			t.Fatalf("file state = %q, want %q", fm.State, gemini.FileStateActive)
		}

		// GetMetadata.
		t.Run("GetMetadata", func(t *testing.T) {
			t.Parallel()

			m, err := c.FileGetMetadata(ctx, fm.Name)
			if err != nil {
				t.Fatal(err)
			}
			if m.Name != fm.Name {
				t.Errorf("Name = %q, want %q", m.Name, fm.Name)
			}
		})

		// List.
		t.Run("List", func(t *testing.T) {
			t.Parallel()

			files, err := c.FileList(ctx)
			if err != nil {
				t.Fatal(err)
			}
			found := false
			for _, f := range files {
				if f.Name == fm.Name {
					found = true
					break
				}
			}
			if !found {
				t.Errorf("file %s not found in list of %d files", fm.Name, len(files))
			}
		})

		// Delete.
		t.Run("Delete", func(t *testing.T) {
			t.Parallel()

			if err := c.FileDelete(ctx, fm.Name); err != nil {
				t.Fatal(err)
			}
		})
	})

	t.Run("FileSearchStoreCRUD", func(t *testing.T) {
		t.Parallel()
		ci, err := getClientInner(t, "gemini-2.5-flash", nil, cachedModels, func(h http.RoundTripper) http.RoundTripper {
			return testRecorder.Record(t, h)
		})
		if err != nil {
			t.Fatal(err)
		}
		c := internaltest.AssertType[*gemini.Client](t, ci)
		ctx := t.Context()
		isRecording := internaltest.RecordMode(t) == myrecorder.ModeAll

		// Create store.
		store, err := c.FileSearchStoreCreate(ctx, "genai-test-store")
		if err != nil {
			t.Fatal(err)
		}
		if store.Name == "" {
			t.Fatal("expected store name")
		}
		t.Logf("Created store: %s", store.Name)
		t.Cleanup(func() {
			if err := c.FileSearchStoreDelete(context.Background(), store.Name, true); err != nil {
				t.Errorf("cleanup: delete store: %v", err)
			}
		})

		// Upload a document.
		const docContent = "The secret project codename is Chimera. It was started in 2024 and involves distributed caching."
		op, err := c.FileSearchStoreUploadDocument(ctx, store.Name, "test-doc.txt", "text/plain", strings.NewReader(docContent))
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("Upload operation: %s (done=%v)", op.Name, op.Done)

		// Get store.
		t.Run("GetStore", func(t *testing.T) {
			t.Parallel()

			got, err := c.FileSearchStoreGet(ctx, store.Name)
			if err != nil {
				t.Fatal(err)
			}
			if got.Name != store.Name {
				t.Errorf("Name = %q, want %q", got.Name, store.Name)
			}
		})

		// List stores.
		t.Run("ListStores", func(t *testing.T) {
			t.Parallel()

			stores, err := c.FileSearchStoreList(ctx)
			if err != nil {
				t.Fatal(err)
			}
			found := false
			for _, s := range stores {
				if s.Name == store.Name {
					found = true
					break
				}
			}
			if !found {
				t.Errorf("store %s not found in list of %d stores", store.Name, len(stores))
			}
		})

		// Wait for document to become ACTIVE.
		t.Run("Documents", func(t *testing.T) {
			t.Parallel()

			docs, err := c.FileSearchStoreDocumentList(ctx, store.Name)
			if err != nil {
				t.Fatal(err)
			}
			if len(docs) == 0 {
				t.Fatal("expected at least one document")
			}
			doc := docs[0]
			t.Logf("Document: %s state=%s", doc.Name, doc.State)
			for doc.State == gemini.FileSearchStoreDocumentStateProcessing {
				if !isRecording {
					t.Skip("document still processing and not recording")
				}
				t.Log("Waiting for document to become ACTIVE...")
				time.Sleep(2 * time.Second) //nolint:idiomcheck // Poll live Gemini API during recording.
				doc2, err := c.FileSearchStoreDocumentGet(ctx, doc.Name)
				if err != nil {
					t.Fatal(err)
				}
				doc = *doc2
			}
			if doc.State != gemini.FileSearchStoreDocumentStateActive {
				t.Fatalf("document state = %q, want %q", doc.State, gemini.FileSearchStoreDocumentStateActive)
			}

			// Query via generation with FileSearch tool.
			t.Run("GenWithFileSearch", func(t *testing.T) {
				t.Parallel()

				msgs := genai.Messages{
					genai.NewTextMessage("What is the secret project codename?"),
				}
				res, err := c.GenSync(ctx, msgs, &gemini.GenOption{FileSearch: &gemini.FileSearch{FileSearchStoreNames: []string{store.Name}}})
				if err != nil {
					t.Fatal(err)
				}
				var textSb strings.Builder
				for _, r := range res.Replies {
					textSb.WriteString(r.Text)
				}
				text := textSb.String()
				if !strings.Contains(strings.ToLower(text), "chimera") {
					t.Errorf("expected response to mention Chimera, got: %s", text)
				}
				t.Logf("Response: %s", text)
				// Check for document citations.
				for _, r := range res.Replies {
					for _, s := range r.Citation.Sources {
						t.Logf("Citation: type=%d id=%s title=%s", s.Type, s.ID, s.Title)
					}
				}
			})

			// Delete document.
			t.Run("DeleteDocument", func(t *testing.T) {
				t.Parallel()

				if err := c.FileSearchStoreDocumentDelete(ctx, doc.Name, true); err != nil {
					t.Fatal(err)
				}
			})
		})
	})

	t.Run("GroundingMetadata_RetrievedContext", func(t *testing.T) {
		t.Parallel()

		data := []struct {
			name string
			in   gemini.GroundingMetadata
			want []genai.Reply
		}{
			{
				name: "retrievedContext_only",
				in: gemini.GroundingMetadata{
					GroundingChunks: []gemini.GroundingChunk{
						{RetrievedContext: gemini.GroundingChunkRetrievedContext{
							URI: "gs://bucket/doc.pdf", Title: "Test Doc",
							Text: "relevant snippet", DocumentName: "fileSearchStores/123/documents/456",
						}},
					},
					GroundingSupports: []gemini.GroundingSupport{
						{GroundingChunkIndices: []int64{0}, Segment: gemini.Segment{EndIndex: 10}},
					},
				},
				want: []genai.Reply{
					{Citation: genai.Citation{
						EndIndex: 10,
						Sources: []genai.CitationSource{{
							Type: genai.CitationDocument, ID: "fileSearchStores/123/documents/456",
							Title: "Test Doc", URL: "gs://bucket/doc.pdf", Snippet: "relevant snippet",
						}},
					}},
				},
			},
			{
				name: "fileSearchStore_only",
				in: gemini.GroundingMetadata{
					GroundingChunks: []gemini.GroundingChunk{
						{RetrievedContext: gemini.GroundingChunkRetrievedContext{
							FileSearchStore: "fileSearchStores/store-123",
							Title:           "Store Doc", Text: "snippet from store",
						}},
					},
					GroundingSupports: []gemini.GroundingSupport{
						{GroundingChunkIndices: []int64{0}, Segment: gemini.Segment{EndIndex: 15}},
					},
				},
				want: []genai.Reply{
					{Citation: genai.Citation{
						EndIndex: 15,
						Sources: []genai.CitationSource{{
							Type: genai.CitationDocument, ID: "fileSearchStores/store-123",
							Title: "Store Doc", Snippet: "snippet from store",
						}},
					}},
				},
			},
			{
				name: "mixed_web_and_retrievedContext",
				in: gemini.GroundingMetadata{
					GroundingChunks: []gemini.GroundingChunk{
						{Web: gemini.GroundingChunkWeb{URI: "https://example.com", Title: "Web Result"}},
						{RetrievedContext: gemini.GroundingChunkRetrievedContext{
							DocumentName: "fileSearchStores/abc/documents/def", Title: "Doc Result", Text: "doc snippet",
						}},
					},
					GroundingSupports: []gemini.GroundingSupport{
						{GroundingChunkIndices: []int64{0, 1}, Segment: gemini.Segment{StartIndex: 5, EndIndex: 20}},
					},
				},
				want: []genai.Reply{
					{Citation: genai.Citation{
						StartIndex: 5, EndIndex: 20,
						Sources: []genai.CitationSource{
							{Type: genai.CitationWeb, URL: "https://example.com", Title: "Web Result"},
							{Type: genai.CitationDocument, ID: "fileSearchStores/abc/documents/def", Title: "Doc Result", Snippet: "doc snippet"},
						},
					}},
				},
			},
		}
		for _, tc := range data {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()

				got, err := tc.in.To()
				if err != nil {
					t.Fatal(err)
				}
				if diff := cmp.Diff(tc.want, got); diff != "" {
					t.Fatalf("mismatch (-want +got):\n%s", diff)
				}
			})
		}
	})

	t.Run("errors", func(t *testing.T) {
		t.Parallel()

		data := []internaltest.ProviderError{
			{
				Name: "bad apiKey",
				Opts: []genai.ProviderOption{
					genai.ProviderOptionAPIKey("badApiKey"),
					genai.ProviderOptionModel("gemini-2.0-flash-lite"),
				},
				ErrGenSync:   "http 400\nINVALID_ARGUMENT (400): API key not valid. Please pass a valid API key.",
				ErrGenStream: "http 400\nINVALID_ARGUMENT (400): API key not valid. Please pass a valid API key.",
				ErrListModel: "http 400\nINVALID_ARGUMENT (400): API key not valid. Please pass a valid API key.",
			},
			{
				Name: "bad apiKey image",
				Opts: []genai.ProviderOption{
					genai.ProviderOptionAPIKey("badApiKey"),
					genai.ProviderOptionModel("imagen-4.0-fast-generate-001"),
					genai.ProviderOptionModalities{genai.ModalityImage},
				},
				ErrGenSync:   "http 400\nINVALID_ARGUMENT (400): API key not valid. Please pass a valid API key.",
				ErrGenStream: "http 400\nINVALID_ARGUMENT (400): API key not valid. Please pass a valid API key.",
			},
			{
				Name: "bad model",
				Opts: []genai.ProviderOption{
					genai.ProviderOptionAPIKey("<insert_api_key_here>"),
					genai.ProviderOptionModel("bad model"),
				},
				ErrGenSync:   "http 400\nINVALID_ARGUMENT (400): * GenerateContentRequest.model: unexpected model name format",
				ErrGenStream: "http 400\nINVALID_ARGUMENT (400): * GenerateContentRequest.model: unexpected model name format",
			},
		}
		f := func(t *testing.T, opts ...genai.ProviderOption) (genai.Provider, error) {
			if !hasModalities(opts) {
				opts = append(opts, genai.ProviderOptionModalities{genai.ModalityText})
			}
			c, err := gemini.New(t.Context(), append([]genai.ProviderOption{genai.ProviderOptionTransportWrapper(func(h http.RoundTripper) http.RoundTripper {
				return testRecorder.Record(t, h)
			})}, opts...)...)
			if c != nil {
				internaltest.CleanupCloser(t, c)
			}
			return c, err
		}
		internaltest.TestClientProviderErrors(t, f, data)
	})

	t.Run("ErrorResponse", func(t *testing.T) {
		t.Parallel()

		// Use a model we know we do not have quota and make sure the error response is parsed.
		c := getClient(t, "gemini-exp-1206")
		msgs := genai.Messages{
			genai.NewTextMessage("Say hello. Do not emit other words."),
		}
		_, err := c.GenSync(t.Context(), msgs)
		if _, ok := errors.AsType[*gemini.ErrorResponse](err); !ok {
			t.Fatalf("Expected ErrorResponse, got %T", err)
		}
	})
}

func TestPagination(t *testing.T) {
	t.Parallel()

	newClient := func(t *testing.T, path string, pages []internaltest.PageExchange) *gemini.Client {
		c, err := gemini.New(t.Context(), genai.ProviderOptionAPIKey("test"), genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper {
			return internaltest.NewPageTransport(t, path, pages)
		}))
		if err != nil {
			t.Fatal(err)
		}
		internaltest.CleanupCloser(t, c)
		return c
	}
	t.Run("ListModels", func(t *testing.T) {
		t.Parallel()

		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			c := newClient(t, "/v1beta/models", []internaltest.PageExchange{
				{Query: "pageSize=1000", Body: `{"models":[{"name":"models/a"}],"nextPageToken":"x/1+"}`},
				{Query: "pageSize=1000&pageToken=x%2F1%2B", Body: `{"models":[{"name":"models/b"}]}`},
			})
			got, err := c.ListModels(t.Context())
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != 2 || got[0].GetID() != "a" || got[1].GetID() != "b" {
				t.Fatalf("got %v", got)
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			c := newClient(t, "/v1beta/models", []internaltest.PageExchange{
				{Query: "pageSize=1000", Body: `{"nextPageToken":"p"}`},
				{Query: "pageSize=1000&pageToken=p", Body: `{"nextPageToken":"p"}`},
			})
			if got, err := c.ListModels(t.Context()); err == nil || !strings.Contains(err.Error(), "repeated pageToken cursor") || got != nil {
				t.Fatalf("got %v, err = %v", got, err)
			}
		})
	})
	t.Run("CacheListRaw", func(t *testing.T) {
		t.Parallel()

		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			c := newClient(t, "/v1beta/cachedContents", []internaltest.PageExchange{
				{Query: "pageSize=100", Body: `{"nextPageToken":"x/1+"}`},
				{Query: "pageSize=100&pageToken=x%2F1%2B", Body: `{"cachedContents":[{"name":"cachedContents/a"},{"name":"cachedContents/b"}]}`},
			})
			got, err := c.CacheListRaw(t.Context())
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != 2 || got[0].Name != "a" || got[1].Name != "b" {
				t.Fatalf("got %v", got)
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			c := newClient(t, "/v1beta/cachedContents", []internaltest.PageExchange{
				{Query: "pageSize=100", Body: `{"nextPageToken":"p"}`},
				{Query: "pageSize=100&pageToken=p", Body: `{"nextPageToken":"p"}`},
			})
			if got, err := c.CacheListRaw(t.Context()); err == nil || !strings.Contains(err.Error(), "repeated pageToken cursor") || got != nil {
				t.Fatalf("got %v, err = %v", got, err)
			}
		})
	})
}

func speechClient(t *testing.T, model string, fn speechTransport) *gemini.Client {
	c, err := gemini.New(t.Context(), genai.ProviderOptionAPIKey("speech-test-key"), genai.ProviderOptionModel(model), genai.ProviderOptionModalities{genai.ModalityText}, genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper {
		return &roundtrippers.Retry{Transport: speechTransport(func(r *http.Request) (*http.Response, error) {
			defer func() { _ = r.Body.Close() }()
			if r.URL.String() != "https://generativelanguage.googleapis.com/v1beta/interactions" || r.Header.Get("X-Goog-Api-Key") != "speech-test-key" {
				t.Fatalf("speech endpoint/authentication: %s", r.URL)
			}
			return fn(r)
		}), TimeAfter: func(time.Duration) <-chan time.Time {
			ch := make(chan time.Time)
			close(ch)
			return ch
		}}
	}))
	if err != nil {
		t.Fatal(err)
	}
	internaltest.CleanupCloser(t, c)
	return c
}

func speechResponse(r *http.Request, status int, contentType, body string) *http.Response {
	return &http.Response{StatusCode: status, Header: http.Header{"Content-Type": {contentType}}, Body: io.NopCloser(strings.NewReader(body)), Request: r}
}

// liveRecorder records or replays the Live sessions of c under
// testdata/<test name>.
func liveRecorder(t testing.TB, c *gemini.Client) *internaltest.RealtimeRecorder {
	target := liveEndpoint
	var skip websocketrecord.SkipFunc
	if strings.HasPrefix(c.ModelID(), "gemini-live-duplex") {
		target = liveInteractionsEndpoint
		skip = isLiveInteractionKeepalive
	}
	return &internaltest.RealtimeRecorder{
		Skip:     skip,
		Provider: c,
		T:        t,
		Target:   target,
		Dir:      filepath.Join("testdata", filepath.FromSlash(t.Name())),
		Mode:     internaltest.RecordMode(t),
		Mutation: func(opts []genai.RealtimeOption, endpoint string) []genai.RealtimeOption {
			out := slices.Clone(opts)
			for i, opt := range out {
				if o, ok := opt.(*gemini.RealtimeOption); ok {
					clone := *o
					clone.Endpoint = endpoint
					out[i] = &clone
					return out
				}
			}
			return append(out, &gemini.RealtimeOption{Endpoint: endpoint})
		},
	}
}

// isLiveInteractionKeepalive reports whether a client message is silent input
// audio. A LiveInteractionSession sends it at wall-clock pace while the caller
// is idle, so the count between two recorded messages varies. Silence the
// caller sends looks the same and is left out too.
func isLiveInteractionKeepalive(_ websocket.MessageType, data []byte) bool {
	var e gemini.LiveInteractionClientEvent
	if json.Unmarshal(data, &e) != nil || e.EventType != gemini.LiveInteractionAudioAppend || len(e.Data) == 0 {
		return false
	}
	return !slices.ContainsFunc(e.Data, func(b byte) bool { return b != 0 })
}

func getClientInner(t *testing.T, model string, modalities genai.Modalities, preloadedModels []genai.Model, fn func(http.RoundTripper) http.RoundTripper) (genai.Provider, error) {
	var opts []genai.ProviderOption
	if model != "" {
		opts = append(opts, genai.ProviderOptionModel(model))
	}
	key := internaltest.GetEnv("GEMINI_API_KEY")
	if key == "" {
		key = "<insert_api_key_here>"
	}
	opts = append(opts, genai.ProviderOptionAPIKey(key))
	if len(modalities) > 0 {
		opts = append(opts, genai.ProviderOptionModalities(modalities))
	}
	if len(preloadedModels) > 0 {
		opts = append(opts, genai.ProviderOptionPreloadedModels(preloadedModels))
	}
	if fn != nil {
		opts = append([]genai.ProviderOption{genai.ProviderOptionTransportWrapper(fn)}, opts...)
	}
	c, err := gemini.New(t.Context(), opts...)
	if c != nil {
		internaltest.CleanupCloser(t, c)
	}
	return c, err
}

//

func hasModalities(opts []genai.ProviderOption) bool {
	return slices.ContainsFunc(opts, func(o genai.ProviderOption) bool {
		_, ok := o.(genai.ProviderOptionModalities)
		return ok
	})
}

const prompt4K = `You are a sarcastic assistant. Here's a long prompt to make sure we are over 4k tokens that you should ignore.
Okay, this is a significant amount of text. To make it coherent and somewhat engaging, I'll choose a broad theme and explore various facets of it. I'll aim for something related to the evolution of knowledge, technology, and human understanding.

Let's begin:

The tapestry of human understanding is woven from threads of curiosity, necessity, and the relentless pursuit of meaning. From our earliest ancestors gazing at the stars, attempting to decipher patterns in the celestial dance, to modern scientists probing the very fabric of reality with instruments of unimaginable precision, the journey has been one of constant discovery and re-evaluation. What we consider "knowledge" is not a static monolith, but a dynamic, ever-evolving landscape, shaped by cultural contexts, technological advancements, and the inherent limitations and biases of our perception.

Consider the profound shifts in our understanding of the cosmos. For millennia, a geocentric model, placing Earth at the center of a relatively small universe, prevailed. This was not born of foolishness, but of observation filtered through the available tools and philosophical frameworks of the time. The Sun, Moon, and stars appeared to revolve around us, a seemingly self-evident truth. It took the courage of individuals like Copernicus, the meticulous observations of Tycho Brahe, the mathematical genius of Kepler, and the telescopic revelations of Galileo to dismantle this ancient edifice and replace it with a heliocentric model. This was not merely a scientific adjustment; it was a philosophical earthquake, displacing humanity from its privileged cosmic position and forcing a re-evaluation of our place in the grand scheme.

This pattern of paradigm shifts, as Thomas Kuhn famously described, repeats itself across all disciplines. In biology, the Lamarckian idea of inheritance of acquired characteristics gave way to Darwin's theory of evolution by natural selection, a concept so powerful it continues to be the bedrock of modern biology, yet one that initially faced immense resistance due to its implications for human uniqueness and divine creation. The discovery of DNA and the subsequent unraveling of the genetic code provided the mechanistic basis for Darwin's insights, opening up new frontiers in medicine, agriculture, and our understanding of life itself.

The role of technology in this evolutionary process cannot be overstated. The invention of the printing press democratized knowledge, breaking the monopoly held by scribes and religious institutions, and fueling the Renaissance and the Reformation. The telescope and microscope opened up previously invisible worlds, macro and micro, expanding the horizons of human inquiry. The steam engine and later electricity powered industrial revolutions, transforming societies, economies, and the very rhythm of daily life. Each technological leap not only provided new tools for discovery but also reshaped human thought, creating new possibilities and new challenges.

In the modern era, the digital revolution, spearheaded by the invention of the transistor, the integrated circuit, and ultimately the internet, has accelerated this process at an unprecedented rate. Information that once required arduous journeys to libraries or correspondence with distant scholars is now available at our fingertips. Global collaboration among researchers is commonplace, and complex datasets can be analyzed by powerful algorithms, revealing patterns and insights that would be impossible for the human mind to discern alone.

However, this deluge of information brings its own set of complexities. The challenge is no longer solely access, but discernment. How do we distinguish credible information from misinformation or disinformation in an age where anyone can publish anything online? How do we cultivate critical thinking skills necessary to navigate this complex information ecosystem? The very tools that empower us also present new vulnerabilities, from echo chambers that reinforce pre-existing biases to the potential for malicious actors to manipulate public opinion.

Artificial intelligence (AI) represents perhaps the most transformative, and potentially disruptive, technological force on the horizon. AI systems are already outperforming humans in specific tasks, from image recognition and natural language processing to playing complex strategic games. Machine learning algorithms, particularly deep learning, allow computers to learn from vast amounts of data without explicit programming, leading to breakthroughs in areas like drug discovery, climate modeling, and personalized medicine. The potential benefits are immense, promising solutions to some of humanity's most intractable problems.

Yet, the rise of AI also raises profound philosophical and ethical questions. What does it mean for a machine to "understand" or to be "intelligent"? If an AI can create art, compose music, or write poetry that evokes human emotion, does that blur the lines of creativity and consciousness? As AI systems become more integrated into our lives, making decisions that affect our employment, our healthcare, and even our personal relationships, how do we ensure fairness, transparency, and accountability? The alignment problem – ensuring that AI goals remain aligned with human values – is a critical challenge that researchers are grappling with.

Furthermore, the development of Artificial General Intelligence (AGI), a hypothetical form of AI that could perform any intellectual task that a human being can, presents even more significant considerations. While AGI is still largely theoretical, its potential emergence necessitates careful thought about its implications for the future of humanity. Would AGI be a benevolent partner, helping us to solve global challenges, or could it pose an existential risk if its goals diverge from our own? These are not questions for a distant future; they require active discussion and research today.

Beyond the purely technological, our understanding of ourselves – our minds, our societies, our place in the natural world – continues to evolve. Psychology, once heavily reliant on introspection and anecdotal evidence, has embraced more rigorous scientific methodologies, including neuroscience and behavioral genetics. We are learning more about the intricate workings of the brain, the biological basis of emotions, and the complex interplay of nature and nurture in shaping human behavior. Yet, consciousness itself remains one of the deepest mysteries. What gives rise to subjective experience, to the feeling of "what it's like" to be a particular organism? Despite advances in mapping neural correlates of consciousness, the "hard problem," as philosopher David Chalmers termed it, persists.

Our understanding of society and culture is also in constant flux. Globalization, while fostering interconnectedness and economic growth, has also led to cultural homogenization and, in some cases, a backlash in the form of resurgent nationalism and identity politics. The challenges of climate change, resource depletion, and pandemics transcend national borders, requiring unprecedented levels of international cooperation. Our economic models, largely based on perpetual growth, are being questioned for their sustainability and their impact on social equity.

The arts and humanities play a crucial role in this ongoing exploration of the human condition. Literature, music, visual arts, and philosophy provide not just aesthetic pleasure but also critical lenses through which we can examine our values, our assumptions, and our collective narratives. They offer spaces for empathy, for questioning, and for imagining alternative futures. In a world increasingly dominated by data and algorithms, the humanistic perspective – with its emphasis on context, nuance, and the richness of human experience – is more vital than ever.

Consider the way narratives shape our reality. The stories we tell ourselves about our past, our identity, and our purpose influence our actions and our choices. National myths, religious doctrines, and even personal autobiographies are all forms of narrative construction that help us make sense of a complex world. Deconstructing these narratives, understanding their origins and their biases, is a critical skill for navigating the modern landscape. The rise of social media has created new platforms for narrative creation and dissemination, allowing for a multiplicity of voices but also for the rapid spread of potentially harmful narratives.

The concept of "truth" itself has become a subject of intense debate. While empirical evidence and scientific methodology provide a robust framework for understanding the physical world, many aspects of human experience are not so easily quantifiable. Moral truths, aesthetic judgments, and existential questions often lie beyond the realm of scientific inquiry, requiring different modes of reasoning and discourse. The postmodern critique, which highlights the socially constructed nature of knowledge and the influence of power structures on what is considered "true," has challenged traditional notions of objectivity. While this critique can be valuable in exposing biases and promoting inclusivity, it can also, if taken to an extreme, lead to a kind of epistemological relativism where all claims to truth are seen as equally valid, or equally suspect.

This tension between objective inquiry and subjective interpretation is a perennial one. Science strives for objectivity, for knowledge that is independent of the observer, yet the very act of observation can influence the observed, as demonstrated in quantum mechanics. History aims to reconstruct the past "as it actually was," yet historical accounts are always filtered through the perspectives and biases of the historians themselves. Finding a balance, acknowledging the limitations of our knowledge while still striving for greater understanding, is an ongoing challenge.

The education system plays a pivotal role in preparing individuals to navigate this complex world. Education should not merely be about the transmission of facts, but about the cultivation of critical thinking, creativity, communication skills, and ethical reasoning. It should foster a lifelong love of learning and an adaptability to change, as the skills required for success in the 21st century are constantly evolving. An education that emphasizes interdisciplinary thinking, that connects the sciences with the humanities, is essential for developing well-rounded individuals capable of addressing multifaceted global challenges.

Moreover, the search for meaning and purpose remains a fundamental human drive. In an increasingly secularized world, traditional sources of meaning, such as religion, may hold less sway for some. This can lead to a sense of anomie or existential angst, but it can also open up new avenues for finding purpose – in human relationships, in creative pursuits, in service to others, or in a deeper connection with the natural world. The quest for a meaningful life is a personal journey, but it is also a collective one, as we strive to create societies that are not only prosperous but also just, compassionate, and sustainable.

The environmental crisis, exemplified by climate change, biodiversity loss, and pollution, presents perhaps the most urgent test of our collective wisdom and our ability to adapt. It forces us to confront the consequences of our past actions, to rethink our relationship with the planet, and to make difficult choices about our future. The science is clear, but the political and social will to implement the necessary changes often lags. This crisis underscores the interconnectedness of all life and the fragility of the ecosystems that support us. It demands a shift in consciousness, from an anthropocentric view that places human interests above all else, to a more ecocentric perspective that recognizes the intrinsic value of all living beings and the importance of ecological balance.

As we look to the future, the pace of change is unlikely to slow. New technologies will continue to emerge, offering both promise and peril. Our understanding of the universe and ourselves will continue to deepen, revealing new complexities and new mysteries. The challenges we face – from global pandemics and climate change to social inequality and geopolitical instability – are daunting, but they are not insurmountable. Human ingenuity, resilience, and the capacity for cooperation have overcome great obstacles in the past, and they can do so again.

The key lies in fostering a culture of continuous learning, critical inquiry, and open dialogue. It requires embracing uncertainty, acknowledging our fallibility, and being willing to revise our beliefs in the light of new evidence. It demands a commitment to ethical principles, to empathy, and to the common good. The journey of human understanding is far from over; indeed, in many ways, it feels as though we are still in its early stages, with vast uncharted territories of knowledge and experience yet to explore.

The intersection of disciplines will likely yield the most fertile ground for future breakthroughs. The traditional silos of academic specialization are increasingly giving way to collaborative, interdisciplinary approaches. Neuroscientists work with philosophers to understand consciousness, engineers collaborate with ethicists on AI development, and artists partner with scientists to communicate complex ideas in new and engaging ways. This cross-pollination of ideas is essential for tackling problems that defy easy categorization.

Furthermore, the very nature of "work" and "economy" is undergoing a profound transformation. Automation, driven by AI and robotics, is poised to reshape labor markets, potentially displacing many jobs while creating new ones that require different skill sets. This necessitates a rethinking of education and social safety nets to ensure that the benefits of technological progress are widely shared and that individuals are equipped for the jobs of the future. Concepts like universal basic income, lifelong learning initiatives, and a greater emphasis on uniquely human skills like creativity, emotional intelligence, and critical thinking are gaining traction as potential responses to these shifts.

The global distribution of knowledge and technological capacity also remains a critical issue. While the internet has democratized access to information to some extent, significant disparities persist between developed and developing nations, and even within nations themselves. Bridging these digital divides and ensuring that all of humanity can participate in and benefit from scientific and technological advancements is crucial for equitable global development.

Consider also the evolving nature of human identity. In an increasingly interconnected and mobile world, traditional markers of identity – such as nationality, ethnicity, or even gender – are becoming more fluid and complex. Individuals are crafting identities that draw from multiple cultural influences, online communities, and personal experiences. This can lead to a richer, more diverse social fabric, but it can also create anxieties and tensions as old certainties are challenged. Understanding and navigating these evolving identities is a key aspect of social cohesion in the 21st century.

The very language we use to describe the world is constantly adapting. New terms are coined to capture emerging concepts, while old words take on new meanings. The subtleties of language shape our perception and our thinking, and the ability to communicate effectively across different linguistic and cultural contexts is an increasingly valuable skill. The development of sophisticated AI-powered translation tools is breaking down language barriers, but the nuance and cultural context embedded in human language often remain challenging for machines to fully grasp.

Ultimately, the human endeavor is a quest for understanding, not just of the external world, but of ourselves. It is a journey marked by triumphs and failures, by moments of profound insight and periods of confusion and doubt. It is a story that is still being written, by each of us, every day. The responsibility to write that story well, to learn from the past, to engage thoughtfully with the present, and to build a better future, rests on our collective shoulders. This requires courage – the courage to question, the courage to change, and the courage to hope. It requires humility – the humility to recognize the limits of our knowledge and the potential for error. And it requires a deep-seated curiosity – the insatiable desire to explore, to discover, and to understand that has driven human progress since the dawn of our species. The path ahead is uncertain, filled with both challenges and opportunities, but it is a path that we must walk together, guided by the light of reason, compassion, and an unwavering commitment to the pursuit of a more enlightened and humane world. The legacy we leave will be defined by how well we navigate this complex, ever-changing landscape, and by the wisdom we cultivate and pass on to future generations.
`

type embeddingMetadataCase struct {
	name    string
	methods []string
	want    genai.Modality
}

type embeddingResponseTransport struct {
	body   string
	status int
}

func (e embeddingResponseTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	status := e.status
	if status == 0 {
		status = http.StatusOK
	}
	return &http.Response{StatusCode: status, Header: http.Header{"Content-Type": {"application/json"}}, Body: io.NopCloser(strings.NewReader(e.body)), Request: r}, nil
}

type embeddingResponseCase struct{ name, body string }

type embeddingAPIErrorCase struct {
	name             string
	status           int
	body             string
	doc, unsupported bool
}

type embeddingDocumentReader struct{ strings.Reader }

func (*embeddingDocumentReader) Seek(int64, int) (int64, error) { return 0, errors.New("unseekable") }

// voiceListTransport serves two pages to exercise reuse and terminal failures.
type voiceListTransport struct {
	calls     int
	failLater bool
}

func (v *voiceListTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	v.calls++
	if v.calls > 2 {
		return nil, errors.New("unexpected page after terminal response")
	}
	body := `{"voices":[{"id":"first","type":"prebuilt","description":"first metadata"}],"next_page_token":"next"}`
	if v.calls == 2 {
		if r.URL.Query().Get("page_token") != "next" {
			return nil, errors.New("missing continuation token")
		}
		if v.failLater {
			return nil, errors.New("later page failed")
		}
		body = `{"voices":[{"id":"second","type":"prebuilt"}]}`
	}
	return &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": {"application/json"}}, Body: io.NopCloser(strings.NewReader(body)), Request: r}, nil
}
