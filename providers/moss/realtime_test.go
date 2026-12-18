// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests MOSS-Live sessions against a scripted WebSocket peer.

package moss_test

import (
	"bytes"
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/coder/websocket"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal/internaltest"
	"github.com/maruel/genai/internal/realtimetest"
	"github.com/maruel/genai/providers/moss"
)

// attach plays the setup handshake for a session without voice, instructions
// or tools.
func attach(t *testing.T, ctx context.Context, ws *websocket.Conn) {
	realtimetest.Read(t, ctx, ws)
	realtimetest.Write(t, ctx, ws, `{"action":"session_attached","data":{"session_id":"session-1"}}`)
	realtimetest.Read(t, ctx, ws)
	realtimetest.Write(t, ctx, ws, `{"action":"media.configured","data":{"error":"","playback":"server","input_audio":{"format":"pcm16","sample_rate":16000},"output_audio":{"format":"pcm16","sample_rate":24000}}}`)
	realtimetest.Read(t, ctx, ws)
}

// endpoint returns the realtime URL of the peer at the http:// URL u.
func endpoint(u string) string {
	return "ws" + strings.TrimPrefix(u, "http") + "/v1/realtime"
}

func newClient(t *testing.T) *moss.Client {
	c, err := moss.New(t.Context(), genai.ProviderOptionAPIKey("local-test"), genai.ProviderOptionModel(string(genai.ModelSOTA)))
	if err != nil {
		t.Fatal(err)
	}
	internaltest.CleanupCloser(t, c)
	return c
}

func testConnectRealtime(t *testing.T) {
	t.Parallel()

	t.Run("valid", func(t *testing.T) {
		t.Parallel()
		pcm := []byte{1, 2, 3, 4}
		u := realtimetest.Peer(t, func(r *http.Request) {
			if r.Header.Get("Authorization") != "Bearer local-test" || r.URL.Path != "/v1/realtime" || r.URL.Query().Get("model") != "moss-live-1.1" {
				t.Errorf("unexpected handshake %s %v", r.URL, r.Header)
			}
		}, func(ctx context.Context, ws *websocket.Conn) {
			m := realtimetest.Read(t, ctx, ws)
			if id, ok := m["session_id"]; m["action"] != "attach_session" || !ok || id != nil {
				t.Errorf("unexpected attach %#v", m)
			}
			realtimetest.Write(t, ctx, ws, `{"action":"session_attached","data":{"session_id":"session-1","memory_scope":"session","delegation":"none"}}`)
			if m = realtimetest.Read(t, ctx, ws); m["action"] != "change_voice" || m["voice_name"] != "voice-1" {
				t.Errorf("unexpected voice %#v", m)
			}
			realtimetest.Write(t, ctx, ws, `{"action":"voice_changed","data":{"name":"voice-1"}}`)
			m = realtimetest.Read(t, ctx, ws)
			cfg, _ := m["session"].(map[string]any)
			tools, _ := cfg["tools"].([]any)
			tool, _ := tools[0].(map[string]any)
			if m["action"] != "session.update" || cfg["instructions"] != "Be brief." || cfg["reply_language"] != "en" || len(tools) != 1 || tool["type"] != "function" || tool["name"] != "lookup" {
				t.Errorf("unexpected session update %#v", m)
			}
			realtimetest.Write(t, ctx, ws, `{"action":"session.updated","data":{"error":"","tools":["lookup"],"reply_language":"en"}}`)
			m = realtimetest.Read(t, ctx, ws)
			out, _ := m["output_audio"].(map[string]any)
			if m["action"] != "media.configure" || out["format"] != "pcm16" || out["sample_rate"] != 48000.0 || m["playback"] != "server" {
				t.Errorf("unexpected media configuration %#v", m)
			}
			realtimetest.Write(t, ctx, ws, `{"action":"media.configured","data":{"error":"","profile":"custom","playback":"server","input_audio":{"format":"pcm16","sample_rate":16000,"channels":1,"framing":"s16le"},"output_audio":{"format":"pcm16","sample_rate":48000,"channels":1,"framing":"s16le"}}}`)
			if m = realtimetest.Read(t, ctx, ws); m["action"] != "mic_state" || m["enabled"] != true {
				t.Errorf("unexpected microphone state %#v", m)
			}

			if typ, b, err := ws.Read(ctx); err != nil || typ != websocket.MessageBinary || !bytes.Equal(b, pcm) {
				t.Errorf("unexpected audio frame %v %v %v", typ, b, err)
			}
			if m = realtimetest.Read(t, ctx, ws); m["action"] != "conversation.item.create" {
				t.Errorf("unexpected text item %#v", m)
			}
			r, _ := m["item"].(map[string]any)
			if r["type"] != "message" || r["role"] != "user" || r["content"] != "What time is it?" {
				t.Errorf("unexpected text item %#v", m)
			}
			m = realtimetest.Read(t, ctx, ws)
			if r, _ = m["response"].(map[string]any); m["action"] != "response.create" || r["instructions"] == "" {
				t.Errorf("text with Generate did not request a reply: %#v", m)
			}
			for _, e := range []string{
				`{"action":"input.speech.started"}`,
				`{"action":"input.transcript.updated","data":{"text":"What","stable_text":"","turn":"t1"}}`,
				`{"action":"input.transcript.done","data":{"text":"What time is it?","turn":"t1"}}`,
				`{"action":"input.completed","data":{"turn":"t1","outcome":"response","run_id":"run-1"}}`,
				`{"action":"response.created","data":{"run_id":"run-1","turn_id":"turn-1","kind":"speech"}}`,
				`{"action":"response.audio.context","data":{"run_id":"run-1","turn_id":"turn-1","chunk_id":"c1"}}`,
			} {
				realtimetest.Write(t, ctx, ws, e)
			}
			if err := ws.Write(ctx, websocket.MessageBinary, []byte{5, 6}); err != nil {
				t.Error(err)
			}
			for _, e := range []string{
				`{"action":"output.transcript.updated","data":{"text":"Let","run_id":"run-1","turn_id":"turn-1"}}`,
				`{"action":"output.transcript.updated","data":{"text":"Let me","run_id":"run-1","turn_id":"turn-1"}}`,
				`{"action":"output.transcript.done","data":{"text":"Let me check.","run_id":"run-1","turn_id":"turn-1"}}`,
				`{"action":"response.function_call_arguments.done","data":{"type":"response.function_call_arguments.done","response_id":"run-1","item_id":"item-1","call_id":"call-1","name":"lookup","output_index":0,"arguments":"{\"q\":\"time\"}"}}`,
				`{"action":"response.done","data":{"type":"response.done","response":{"id":"run-1","status":"completed","output":[{"type":"function_call","call_id":"call-1","item_id":"item-1","name":"lookup","arguments":"{\"q\":\"time\"}","output_index":0,"status":"completed"}]}}}`,
			} {
				realtimetest.Write(t, ctx, ws, e)
			}

			m = realtimetest.Read(t, ctx, ws)
			if r, _ = m["item"].(map[string]any); m["action"] != "conversation.item.create" || r["type"] != "function_call_output" || r["call_id"] != "call-1" || r["output"] != `{"time":"noon"}` {
				t.Errorf("unexpected tool result %#v", m)
			}
			realtimetest.Write(t, ctx, ws, `{"action":"conversation.item.created","data":{"type":"conversation.item.created","item":{"id":"item-2","type":"function_call_output","call_id":"call-1"}}}`)
			m = realtimetest.Read(t, ctx, ws)
			r, _ = m["response"].(map[string]any)
			if ids, _ := r["call_ids"].([]any); m["action"] != "response.create" || !slices.Equal(ids, []any{"call-1"}) {
				t.Errorf("tool results did not continue the reply: %#v", m)
			}
			// As observed live, the run continues under its ID after the tool
			// results and ends once.
			realtimetest.Write(t, ctx, ws, `{"action":"response.ended","data":{"run_id":"run-1","turn_id":"turn-1","status":"completed"}}`)
			for _, e := range []string{
				`{"action":"response.created","data":{"run_id":"run-2","turn_id":"turn-1","kind":"speech"}}`,
				`{"action":"response.audio.context","data":{"run_id":"run-2","turn_id":"turn-1","chunk_id":"c2"}}`,
				`{"action":"response.audio.stop","data":{"run_id":"run-2","turn_id":"turn-1","reason":"barge_in"}}`,
			} {
				realtimetest.Write(t, ctx, ws, e)
			}
			// Audio already in flight for a stopped run is dropped.
			if err := ws.Write(ctx, websocket.MessageBinary, []byte{7, 8}); err != nil {
				t.Error(err)
			}
			for _, e := range []string{
				`{"action":"response.interrupted","data":{"run_id":"run-2","turn_id":"turn-1","text":"It is","reason":"barge_in"}}`,
				`{"action":"error","data":{"type":"error","error":{"code":"response_queue_full","message":"8 requests waiting","client_event_id":"e1"}}}`,
				`{"action":"session.closing","data":{"code":1000,"reason":"duration_limit","reconnect":true}}`,
			} {
				realtimetest.Write(t, ctx, ws, e)
			}
		})
		c := newClient(t)
		tools := []genai.RealtimeTool{{Name: "lookup", Description: "Look up a fact.", InputSchemaOverride: jsontext.Value(`{"type":"object","properties":{"q":{"type":"string"}}}`)}}
		s, err := c.ConnectRealtime(t.Context(),
			genai.RealtimeOptionInstructions("Be brief."),
			&genai.RealtimeOptionTools{Tools: tools},
			genai.Modalities{genai.ModalityAudio},
			genai.RealtimeTurnServer,
			&genai.RealtimeOptionAudio{Voice: "voice-1", InputTranscription: true, OutputTranscription: true, OutputLanguage: "en-GB", OutputFormat: genai.AudioFormat{SampleRate: 48000}},
			genai.IncludeReasoning,
			&moss.RealtimeOption{Endpoint: endpoint(u)})
		if err != nil {
			t.Fatal(err)
		}
		realtimetest.Close(t, s)
		if info := s.Info(); info.ID != "session-1" || info.InputFormat.SampleRate != 16000 || info.OutputFormat.SampleRate != 48000 || info.TurnDetection != genai.RealtimeTurnServer || info.Capabilities.AudioCommit {
			t.Fatalf("unexpected info %+v", info)
		}
		if err := s.Send(t.Context(), genai.RealtimeInputContent{Commit: true}); err == nil {
			t.Fatal("server turns accepted an explicit commit")
		} else if _, ok := errors.AsType[*base.ErrNotSupported](err); !ok {
			t.Fatal(err)
		}
		if err := s.Send(t.Context(), genai.RealtimeInputContent{Audio: pcm}); err != nil {
			t.Fatal(err)
		}
		if err := s.Send(t.Context(), genai.RealtimeInputContent{Text: "What time is it?", Generate: true}); err != nil {
			t.Fatal(err)
		}
		realtimetest.Receive(t, s, genai.RealtimeEventInputSpeechStart)
		if e := realtimetest.Receive(t, s, genai.RealtimeEventTranscriptInputInterim); e.Content.Text != "What" {
			t.Fatalf("interim transcript %q", e.Content.Text)
		}
		if e := realtimetest.Receive(t, s, genai.RealtimeEventTranscriptInput); e.Content.Text != "What time is it?" || !e.Content.Final {
			t.Fatalf("input transcript %+v", e.Content)
		}
		if e := realtimetest.Receive(t, s, genai.RealtimeEventContentAudio); e.ResponseID != "run-1" || !bytes.Equal(e.Content.Audio, []byte{5, 6}) {
			t.Fatalf("audio %+v", e)
		}
		got := make([]string, 0, 3)
		for range 3 {
			e := realtimetest.Receive(t, s, genai.RealtimeEventTranscriptOutput)
			got = append(got, e.Content.Text)
			if e.ResponseID != "run-1" || e.Content.Final != (len(got) == 3) {
				t.Fatalf("output transcript %+v", e)
			}
		}
		if want := []string{"Let", " me", "Let me check."}; !slices.Equal(got, want) {
			t.Fatalf("output transcripts %q, want %q", got, want)
		}
		e := realtimetest.Receive(t, s, genai.RealtimeEventContentToolCalls)
		if want := []genai.ToolCall{{ID: "call-1", Name: "lookup", Arguments: `{"q":"time"}`}}; !slices.EqualFunc(e.Content.ToolCalls, want, func(a, b genai.ToolCall) bool {
			return a.ID == b.ID && a.Name == b.Name && a.Arguments == b.Arguments
		}) {
			t.Fatalf("tool calls %+v", e.Content.ToolCalls)
		}
		// response.done repeats call-1 and is dropped.
		if err := s.Send(t.Context(), genai.RealtimeInputContent{ToolResults: []genai.ToolCallResult{{ID: "call-1", Name: "lookup", Result: `{"time":"noon"}`}}}); err != nil {
			t.Fatal(err)
		}
		if e := realtimetest.Receive(t, s, genai.RealtimeEventGenerationDone); e.ResponseID != "run-1" {
			t.Fatalf("generation done %+v", e)
		}
		if e := realtimetest.Receive(t, s, genai.RealtimeEventTurnDone); e.ResponseID != "run-1" {
			t.Fatalf("turn done %+v", e)
		}
		if e := realtimetest.Receive(t, s, genai.RealtimeEventInterrupted); e.ResponseID != "run-2" {
			t.Fatalf("interrupted %+v", e)
		}
		realtimetest.Receive(t, s, genai.RealtimeEventGenerationDone)
		realtimetest.Receive(t, s, genai.RealtimeEventTurnDone)
		if e := realtimetest.Receive(t, s, genai.RealtimeEventError); e.Error.Code != "response_queue_full" || e.Error.EventID != "e1" {
			t.Fatalf("error %+v", e.Error)
		}
		e = realtimetest.Receive(t, s, genai.RealtimeEventProvider)
		if c, ok := e.ProviderEvent.(*moss.SessionClosing); !ok || !c.Reconnect || c.Reason != "duration_limit" {
			t.Fatalf("provider event %#v", e.ProviderEvent)
		}
	})

	t.Run("background", func(t *testing.T) {
		t.Parallel()
		u := realtimetest.Peer(t, nil, func(ctx context.Context, ws *websocket.Conn) {
			realtimetest.Read(t, ctx, ws)
			realtimetest.Write(t, ctx, ws, `{"action":"session_attached","data":{"session_id":"session-1"}}`)
			m := realtimetest.Read(t, ctx, ws)
			cfg, _ := m["session"].(map[string]any)
			tools, _ := cfg["tools"].([]any)
			// Async is async_query with ReadOnly and async_effect without it.
			want := []string{"lookup <nil> <nil>", "weather async_query true", "send async_effect <nil>", "check <nil> true"}
			got := make([]string, 0, len(tools))
			for _, v := range tools {
				d, _ := v.(map[string]any)
				got = append(got, fmt.Sprintf("%v %v %v", d["name"], d["execution_mode"], d["read_only"]))
			}
			if !slices.Equal(got, want) {
				t.Errorf("tool declarations %q, want %q", got, want)
			}
			realtimetest.Write(t, ctx, ws, `{"action":"session.updated","data":{"error":"","tools":["lookup","weather","send","check"]}}`)
			realtimetest.Read(t, ctx, ws)
			realtimetest.Write(t, ctx, ws, `{"action":"media.configured","data":{"error":"","playback":"server","input_audio":{"format":"pcm16","sample_rate":16000},"output_audio":{"format":"pcm16","sample_rate":24000}}}`)
			realtimetest.Read(t, ctx, ws)
			// As observed live, an async call has no type and no response.done,
			// and its run ends before the result.
			for _, e := range []string{
				`{"action":"response.created","data":{"run_id":"run-1","turn_id":"1","kind":"speech"}}`,
				`{"action":"response.function_call_arguments.done","data":{"arguments":"{\"city\":\"London\"}","arguments_sha256":"x","call_id":"call-a","execution_mode":"async_query","name":"weather","response_id":"run-hidden","revision":1,"task_id":"run-1.call_1"}}`,
				`{"action":"response.ended","data":{"run_id":"run-1","turn_id":"1","status":"completed"}}`,
				`{"action":"response.function_call.cancel_requested","data":{"call_id":"call-unknown","reason":"cancelled_or_superseded_or_timeout"}}`,
				`{"action":"response.function_call.cancel_requested","data":{"call_id":"call-a","task_id":"run-1.call_1","revision":1,"reason":"cancelled_or_superseded_or_timeout"}}`,
				`{"action":"response.function_call_arguments.done","data":{"arguments":"{\"city\":\"Paris\"}","arguments_sha256":"y","call_id":"call-b","execution_mode":"async_query","name":"weather","response_id":"run-hidden-2","revision":2,"task_id":"run-1.call_1"}}`,
			} {
				realtimetest.Write(t, ctx, ws, e)
			}
			m = realtimetest.Read(t, ctx, ws)
			if r, _ := m["item"].(map[string]any); m["action"] != "conversation.item.create" || r["call_id"] != "call-b" {
				t.Errorf("unexpected tool result %#v", m)
			}
			realtimetest.Write(t, ctx, ws, `{"action":"conversation.item.created","data":{"item":{"id":"item-b","type":"function_call_output","call_id":"call-b"}}}`)
			m = realtimetest.Read(t, ctx, ws)
			r, _ := m["response"].(map[string]any)
			if ids, _ := r["call_ids"].([]any); m["action"] != "response.create" || !slices.Equal(ids, []any{"call-b"}) {
				t.Errorf("late result did not request a reply: %#v", m)
			}
			for _, e := range []string{
				`{"action":"response.created","data":{"run_id":"run-2","turn_id":"1","kind":"speech"}}`,
				`{"action":"response.ended","data":{"run_id":"run-2","turn_id":"1","status":"completed"}}`,
				// weather is declared async_query, not async_effect.
				`{"action":"response.function_call_arguments.done","data":{"arguments":"{}","call_id":"call-c","execution_mode":"async_effect","name":"weather","response_id":"run-3"}}`,
			} {
				realtimetest.Write(t, ctx, ws, e)
			}
		})
		schema := jsontext.Value(`{"type":"object","properties":{"city":{"type":"string"}}}`)
		s, err := newClient(t).ConnectRealtime(t.Context(),
			&genai.RealtimeOptionTools{Tools: []genai.RealtimeTool{
				{Name: "lookup", Description: "Look up a fact.", InputSchemaOverride: schema},
				{Name: "weather", Description: "Get the weather.", InputSchemaOverride: schema, ReadOnly: true, Async: true},
				{Name: "send", Description: "Send a message.", InputSchemaOverride: schema, Async: true},
				{Name: "check", Description: "Check a fact.", InputSchemaOverride: schema, ReadOnly: true},
			}},
			&moss.RealtimeOption{Endpoint: endpoint(u)})
		if err != nil {
			t.Fatal(err)
		}
		realtimetest.Close(t, s)
		if e := realtimetest.Receive(t, s, genai.RealtimeEventContentToolCalls); len(e.Content.ToolCalls) != 1 || e.Content.ToolCalls[0].ID != "call-a" {
			t.Fatalf("tool calls %+v", e.Content.ToolCalls)
		}
		// The turn ends while the background call is pending.
		realtimetest.Receive(t, s, genai.RealtimeEventGenerationDone)
		if e := realtimetest.Receive(t, s, genai.RealtimeEventTurnDone); e.ResponseID != "run-1" {
			t.Fatalf("turn done %+v", e)
		}
		// The unknown call is ignored. A revision cancels the call and issues a
		// new one.
		if e := realtimetest.Receive(t, s, genai.RealtimeEventToolCallsCancelled); !slices.Equal(e.Content.ToolCallIDs, []string{"call-a"}) {
			t.Fatalf("cancelled %+v", e)
		}
		if e := realtimetest.Receive(t, s, genai.RealtimeEventContentToolCalls); len(e.Content.ToolCalls) != 1 || e.Content.ToolCalls[0].Arguments != `{"city":"Paris"}` {
			t.Fatalf("revised call %+v", e.Content.ToolCalls)
		}
		late := genai.ToolCallResult{ID: "call-a", Name: "weather", Result: "rain"}
		valid := genai.ToolCallResult{ID: "call-b", Name: "weather", Result: "sun"}
		for _, batch := range [][]genai.ToolCallResult{{late}, {valid, late}} {
			err := s.Send(t.Context(), genai.RealtimeInputContent{ToolResults: batch})
			if cancelled, ok := errors.AsType[*genai.RealtimeToolCallCancelledError](err); !ok || !slices.Equal(cancelled.ToolCallIDs, []string{"call-a"}) {
				t.Fatalf("cancelled result: %v", err)
			}
		}
		if err := s.Send(t.Context(), genai.RealtimeInputContent{ToolResults: []genai.ToolCallResult{late, {ID: "call-x", Name: "weather", Result: "?"}}}); err == nil {
			t.Fatal("accepted an unknown result")
		} else if _, ok := errors.AsType[*genai.RealtimeToolCallCancelledError](err); ok {
			t.Fatalf("unknown result classified as cancelled: %v", err)
		}
		if err := s.Send(t.Context(), genai.RealtimeInputContent{ToolResults: []genai.ToolCallResult{valid}}); err != nil {
			t.Fatal(err)
		}
		// The late result starts a new run with its own turn.
		if e := realtimetest.Receive(t, s, genai.RealtimeEventGenerationDone); e.ResponseID != "run-2" {
			t.Fatalf("generation done %+v", e)
		}
		if e := realtimetest.Receive(t, s, genai.RealtimeEventTurnDone); e.ResponseID != "run-2" {
			t.Fatalf("turn done %+v", e)
		}
		for _, err := range s.Receive(t.Context()) {
			if err == nil || err.Error() != "invalid moss realtime function call" {
				t.Fatalf("Receive() = %v", err)
			}
		}
	})

	t.Run("SendRaw", func(t *testing.T) {
		t.Parallel()
		// A task cancel, which the session never sends, as one JSON text frame.
		raw := []byte(`{"action":"session.tool_task.cancel","task_id":"run-1.call_1","expected_revision":1}`)
		type frame struct {
			typ  websocket.MessageType
			data []byte
		}
		got := make(chan frame, 1)
		u := realtimetest.Peer(t, nil, func(ctx context.Context, ws *websocket.Conn) {
			attach(t, ctx, ws)
			typ, b, err := ws.Read(ctx)
			if err != nil {
				t.Error(err)
			}
			got <- frame{typ, b}
		})
		s, err := newClient(t).ConnectRealtime(t.Context(), &moss.RealtimeOption{Endpoint: endpoint(u)})
		if err != nil {
			t.Fatal(err)
		}
		realtimetest.Close(t, s)
		rs, ok := s.(*moss.RealtimeSession)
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

	t.Run("error", func(t *testing.T) {
		t.Parallel()
		t.Run("manual turns", func(t *testing.T) {
			t.Parallel()
			c := newClient(t)
			_, err := c.ConnectRealtime(t.Context(), genai.RealtimeTurnManual)
			if _, ok := errors.AsType[*base.ErrNotSupported](err); !ok {
				t.Fatalf("manual turns returned %v", err)
			}
		})
		t.Run("unsupported output rate", func(t *testing.T) {
			t.Parallel()
			_, err := newClient(t).ConnectRealtime(t.Context(), &genai.RealtimeOptionAudio{OutputFormat: genai.AudioFormat{SampleRate: 22050}})
			if e, ok := errors.AsType[*base.ErrNotSupported](err); !ok || !slices.Equal(e.Options, []string{"RealtimeOptionAudio.OutputFormat"}) {
				t.Fatalf("ConnectRealtime() = %v", err)
			}
		})
		t.Run("unlisted output language", func(t *testing.T) {
			t.Parallel()
			_, err := newClient(t).ConnectRealtime(t.Context(), &genai.RealtimeOptionAudio{OutputLanguage: "nl-BE"})
			if e, ok := errors.AsType[*base.ErrNotSupported](err); !ok || !slices.Equal(e.Options, []string{"RealtimeOptionAudio.OutputLanguage"}) {
				t.Fatalf("ConnectRealtime() = %v", err)
			}
		})
		t.Run("media rejected", func(t *testing.T) {
			t.Parallel()
			u := realtimetest.Peer(t, nil, func(ctx context.Context, ws *websocket.Conn) {
				realtimetest.Read(t, ctx, ws)
				realtimetest.Write(t, ctx, ws, `{"action":"session_attached","data":{"session_id":"session-1"}}`)
				realtimetest.Read(t, ctx, ws)
				realtimetest.Write(t, ctx, ws, `{"action":"media.configured","data":{"error":"unsupported sample_rate"}}`)
			})
			if _, err := newClient(t).ConnectRealtime(t.Context(), &moss.RealtimeOption{Endpoint: endpoint(u)}); err == nil || err.Error() != `moss realtime rejected the media settings: "unsupported sample_rate"` {
				t.Fatalf("ConnectRealtime() = %v", err)
			}
		})
		t.Run("audio without context", func(t *testing.T) {
			t.Parallel()
			u := realtimetest.Peer(t, nil, func(ctx context.Context, ws *websocket.Conn) {
				attach(t, ctx, ws)
				if err := ws.Write(ctx, websocket.MessageBinary, []byte{1, 2}); err != nil {
					t.Error(err)
				}
			})
			s, err := newClient(t).ConnectRealtime(t.Context(), &moss.RealtimeOption{Endpoint: endpoint(u)})
			if err != nil {
				t.Fatal(err)
			}
			realtimetest.Close(t, s)
			for _, err := range s.Receive(t.Context()) {
				if err == nil || err.Error() != "moss realtime sent audio without a context" {
					t.Fatalf("Receive() = %v", err)
				}
			}
			if err := s.Send(t.Context(), genai.RealtimeInputContent{Text: "test"}); err == nil {
				t.Fatal("Send succeeded after a terminal error")
			}
		})
	})
}
