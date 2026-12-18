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
	"slices"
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
				{"mcp wrong type", RealtimeOption{MCPTools: []Tool{{Type: ToolFunction, ServerLabel: "srv", ServerURL: "https://mcp.example"}}}},
				{"mcp missing label", RealtimeOption{MCPTools: []Tool{{Type: ToolMCP, ServerURL: "https://mcp.example"}}}},
				{"mcp missing url and connector", RealtimeOption{MCPTools: []Tool{{Type: ToolMCP, ServerLabel: "srv"}}}},
				{"mcp both url and connector", RealtimeOption{MCPTools: []Tool{{Type: ToolMCP, ServerLabel: "srv", ServerURL: "https://mcp.example", ConnectorID: MCPConnectorGmail}}}},
				{"mcp allowed both", RealtimeOption{MCPTools: []Tool{{Type: ToolMCP, ServerLabel: "srv", ServerURL: "https://mcp.example", AllowedTools: &McpAllowedTools{Names: []string{"a"}, Filter: &McpToolFilter{ReadOnly: new(true)}}}}}},
				{"mcp approval both", RealtimeOption{MCPTools: []Tool{{Type: ToolMCP, ServerLabel: "srv", ServerURL: "https://mcp.example", RequireApproval: &McpRequireApproval{Setting: ApprovalAlways, Filter: &McpApprovalFilter{}}}}}},
				{"mcp approval unknown", RealtimeOption{MCPTools: []Tool{{Type: ToolMCP, ServerLabel: "srv", ServerURL: "https://mcp.example", RequireApproval: &McpRequireApproval{Setting: "maybe"}}}}},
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
		_, err := ConnectRealtimeSession(t.Context(), http.DefaultClient, "gpt-realtime", &genai.RealtimeOptionAudio{OutputLanguage: "fr-CA"})
		if e, ok := errors.AsType[*base.ErrNotSupported](err); !ok || !slices.Equal(e.Options, []string{"RealtimeOptionAudio.OutputLanguage"}) {
			t.Fatalf("output language: got %v, want ErrNotSupported for RealtimeOptionAudio.OutputLanguage", err)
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
			item, _ := itemMsg["item"].(map[string]any)
			content, _ := item["content"].([]any)
			var part map[string]any
			if len(content) != 0 {
				part, _ = content[0].(map[string]any)
			}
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
			genai.IncludeReasoning,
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
		if ev.Usage == nil || ev.Usage.TotalTokens != 3 {
			t.Fatalf("completed usage = %+v", ev.Usage)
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

	t.Run("MCP tools events and approval", func(t *testing.T) {
		t.Parallel()
		approvalCh := make(chan map[string]any, 1)
		endpoint := realtimetest.Peer(t, nil, func(ctx context.Context, ws *websocket.Conn) {
			realtimetest.Write(t, ctx, ws, `{"type":"session.created","event_id":"e0","session":{"id":"sess_mcp","type":"realtime","instructions":"","output_modalities":["audio"],"audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"turn_detection":null,"transcription":null},"output":{"format":{"type":"audio/pcm","rate":24000}}},"tools":[]}}`)
			upd := realtimetest.Read(t, ctx, ws)
			sess, ok := upd["session"].(map[string]any)
			if !ok {
				t.Errorf("unexpected setup %#v", upd)
				return
			}
			sess["id"] = "sess_mcp"
			b, err := json.Marshal(map[string]any{"type": "session.updated", "event_id": "e1", "session": sess})
			if err != nil {
				t.Error(err)
				return
			}
			realtimetest.Write(t, ctx, ws, string(b))
			realtimetest.Write(t, ctx, ws, `{"type":"mcp_list_tools.in_progress","event_id":"e2","item_id":"mcp_list_1"}`)
			realtimetest.Write(t, ctx, ws, `{"type":"mcp_list_tools.completed","event_id":"e3","item_id":"mcp_list_1"}`)
			realtimetest.Write(t, ctx, ws, `{"type":"mcp_list_tools.failed","event_id":"e4","item_id":"mcp_list_2"}`)
			realtimetest.Write(t, ctx, ws, `{"type":"response.mcp_call_arguments.delta","event_id":"e5","response_id":"resp_1","item_id":"mcp_call_1","output_index":0,"delta":"{\"q\":","obfuscation":"x"}`)
			realtimetest.Write(t, ctx, ws, `{"type":"response.mcp_call_arguments.done","event_id":"e6","response_id":"resp_1","item_id":"mcp_call_1","output_index":0,"arguments":"{\"q\":\"go\"}"}`)
			realtimetest.Write(t, ctx, ws, `{"type":"response.mcp_call.in_progress","event_id":"e7","item_id":"mcp_call_1","output_index":0}`)
			realtimetest.Write(t, ctx, ws, `{"type":"response.mcp_call.completed","event_id":"e8","item_id":"mcp_call_1","output_index":0}`)
			realtimetest.Write(t, ctx, ws, `{"type":"response.mcp_call.failed","event_id":"e9","item_id":"mcp_call_2","output_index":1}`)
			realtimetest.Write(t, ctx, ws, `{"type":"conversation.item.added","event_id":"e10","item":{"type":"mcp_approval_request","id":"mcpr_1","server_label":"docs","name":"search","arguments":"{\"q\":\"go\"}"}}`)
			realtimetest.Write(t, ctx, ws, `{"type":"conversation.item.done","event_id":"e11","item":{"type":"mcp_approval_request","id":"mcpr_1","server_label":"docs","name":"search","arguments":"{\"q\":\"go\"}"}}`)
			// Non-approval items on conversation.item.added/done are ignored.
			realtimetest.Write(t, ctx, ws, `{"type":"conversation.item.done","event_id":"e12","item":{"type":"message","id":"msg_1","role":"user"}}`)
			approvalCh <- realtimetest.Read(t, ctx, ws)
			_, _, _ = ws.Read(ctx)
		})
		s, err := ConnectRealtimeSession(t.Context(), http.DefaultClient, "gpt-realtime",
			&genai.RealtimeOptionTools{Tools: []genai.RealtimeTool{{Name: "local_fn", Description: "local", Callback: func(context.Context, *struct{}) (string, error) { return "", nil }}}},
			&RealtimeOption{
				Endpoint: "ws" + strings.TrimPrefix(endpoint, "http"),
				MCPTools: []Tool{{
					Type:            ToolMCP,
					ServerLabel:     "docs",
					ServerURL:       "https://mcp.example.com/sse",
					RequireApproval: &McpRequireApproval{Setting: ApprovalAlways},
				}},
			},
		)
		if err != nil {
			t.Fatal(err)
		}
		realtimetest.Close(t, s)
		rs := internaltest.AssertType[*Session](t, s)
		if !rs.Info().Capabilities.ToolResults {
			t.Fatal("expected ToolResults capability when function tool is present")
		}
		for _, want := range []struct {
			typ    EventType
			itemID string
		}{
			{EventMcpListToolsInProgress, "mcp_list_1"},
			{EventMcpListToolsCompleted, "mcp_list_1"},
			{EventMcpListToolsFailed, "mcp_list_2"},
		} {
			ev := realtimetest.Receive(t, s, genai.RealtimeEventProvider)
			lt, ok := ev.ProviderEvent.(*MCPListToolsEvent)
			if !ok || lt.Type != want.typ || lt.RealtimeEventName() != string(want.typ) || lt.ItemID != want.itemID {
				t.Fatalf("list tools event = %#v, want %+v", ev.ProviderEvent, want)
			}
		}
		ev := realtimetest.Receive(t, s, genai.RealtimeEventProvider)
		if mc, ok := ev.ProviderEvent.(*MCPCallEvent); !ok || mc.Type != EventMcpCallArgsDelta || mc.ResponseID != "resp_1" || mc.ItemID != "mcp_call_1" || mc.Delta != `{"q":` || mc.Obfuscation != "x" {
			t.Fatalf("args delta = %#v", ev.ProviderEvent)
		}
		ev = realtimetest.Receive(t, s, genai.RealtimeEventProvider)
		if mc, ok := ev.ProviderEvent.(*MCPCallEvent); !ok || mc.Type != EventMcpCallArgsDone || mc.Arguments != `{"q":"go"}` {
			t.Fatalf("args done = %#v", ev.ProviderEvent)
		}
		for _, want := range []struct {
			typ    EventType
			itemID string
			idx    int
		}{
			{EventMcpCallInProgress, "mcp_call_1", 0},
			{EventMcpCallCompleted, "mcp_call_1", 0},
			{EventMcpCallFailed, "mcp_call_2", 1},
		} {
			ev = realtimetest.Receive(t, s, genai.RealtimeEventProvider)
			mc, ok := ev.ProviderEvent.(*MCPCallEvent)
			if !ok || mc.Type != want.typ || mc.RealtimeEventName() != string(want.typ) || mc.ItemID != want.itemID || mc.OutputIndex != want.idx {
				t.Fatalf("mcp call event = %#v, want %+v", ev.ProviderEvent, want)
			}
		}
		for _, wantType := range []EventType{EventItemAdded, EventItemDone} {
			ev = realtimetest.Receive(t, s, genai.RealtimeEventProvider)
			ar, ok := ev.ProviderEvent.(*MCPApprovalRequestEvent)
			if !ok || ar.Type != wantType || ar.RealtimeEventName() != string(wantType) || ar.ApprovalRequestID != "mcpr_1" || ar.ServerLabel != "docs" || ar.Name != "search" || ar.Arguments != `{"q":"go"}` {
				t.Fatalf("approval request = %#v, want %q", ev.ProviderEvent, wantType)
			}
		}
		if err := rs.SendMCPApprovalResponse(t.Context(), "", true, ""); err == nil {
			t.Fatal("expected error for empty approvalRequestID")
		}
		if err := rs.SendMCPApprovalResponse(t.Context(), "mcpr_1", true, "allowed"); err != nil {
			t.Fatal(err)
		}
		got := <-approvalCh
		if got["type"] != string(EventItemCreate) {
			t.Fatalf("approval msg = %#v", got)
		}
		item := internaltest.AssertType[map[string]any](t, got["item"])
		if item["type"] != string(ItemMcpApprovalResponse) || item["approval_request_id"] != "mcpr_1" || item["approve"] != true || item["reason"] != "allowed" {
			t.Fatalf("approval item = %#v", item)
		}
	})

	t.Run("MCP acceptTools mismatch", func(t *testing.T) {
		t.Parallel()
		endpoint := realtimetest.Peer(t, nil, func(ctx context.Context, ws *websocket.Conn) {
			realtimetest.Write(t, ctx, ws, `{"type":"session.created","event_id":"e0","session":{"id":"sess_bad","type":"realtime","instructions":"","output_modalities":["audio"],"audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"turn_detection":null,"transcription":null},"output":{"format":{"type":"audio/pcm","rate":24000}}},"tools":[]}}`)
			_ = realtimetest.Read(t, ctx, ws)
			realtimetest.Write(t, ctx, ws, `{"type":"session.updated","event_id":"e1","session":{"id":"sess_bad","type":"realtime","instructions":"","output_modalities":["audio"],"audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"turn_detection":{"type":"server_vad","create_response":true,"interrupt_response":true},"transcription":null},"output":{"format":{"type":"audio/pcm","rate":24000}}},"tools":[{"type":"mcp","server_label":"other","server_url":"https://mcp.example.com/sse"}]}}`)
			_, _, _ = ws.Read(ctx)
		})
		if _, err := ConnectRealtimeSession(t.Context(), http.DefaultClient, "gpt-realtime",
			&RealtimeOption{
				Endpoint: "ws" + strings.TrimPrefix(endpoint, "http"),
				MCPTools: []Tool{{Type: ToolMCP, ServerLabel: "docs", ServerURL: "https://mcp.example.com/sse"}},
			},
		); err == nil {
			t.Fatal("expected acceptTools error")
		}
	})
}
