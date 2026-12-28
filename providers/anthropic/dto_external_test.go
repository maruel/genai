// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for Anthropic response DTOs.

package anthropic_test

import (
	"encoding/json/jsontext"
	"encoding/json/v2"
	"slices"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/maruel/genai"
	"github.com/maruel/genai/providers/anthropic"
)

func TestContent(t *testing.T) {
	t.Parallel()

	t.Run("To", func(t *testing.T) {
		t.Parallel()

		var c anthropic.Content
		const raw = `{"type":"tool_use","id":"call","name":"inspect","input":{"z":1,"c":2,"a":3,"m":4}}`
		if err := json.Unmarshal([]byte(raw), &c); err != nil {
			t.Fatal(err)
		}
		const want = `{"a":3,"c":2,"m":4,"z":1}`
		for range 20 {
			replies, err := c.To()
			if err != nil {
				t.Fatal(err)
			}
			if len(replies) != 1 || replies[0].ToolCall.Arguments != want {
				t.Fatalf("tool arguments do not match %s: %v", want, replies)
			}
		}
	})

	t.Run("FromReply", func(t *testing.T) {
		t.Parallel()

		t.Run("thinking_replay", func(t *testing.T) {
			t.Parallel()

			native := anthropic.Content{Type: anthropic.ContentThinking, Thinking: "signed reasoning", Signature: []byte("signed")}
			replies, err := native.To()
			if err != nil {
				t.Fatal(err)
			}
			r := genai.Result{Replies: replies}
			b, err := json.Marshal(r.Message)
			if err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(b, &r.Message); err != nil {
				t.Fatal(err)
			}
			if len(r.Replies) != 1 || r.Replies[0].Reasoning != "signed reasoning" {
				t.Fatalf("hidden reply: %+v", r.Replies)
			}
			var got anthropic.Content
			if _, err := got.FromReply(&r.Replies[0]); err != nil {
				t.Fatal(err)
			}
			if diff := cmp.Diff(native, got); diff != "" {
				t.Fatal(diff)
			}
		})
		t.Run("thinking_signature", func(t *testing.T) {
			t.Parallel()

			in := genai.Reply{Reasoning: "thinking", Opaque: map[string]any{"signature": []byte("signed")}}
			var got anthropic.Content
			skip, err := got.FromReply(&in)
			if err != nil {
				t.Fatal(err)
			}
			if skip {
				t.Fatal("discarded signed thinking")
			}
			want := anthropic.Content{Type: anthropic.ContentThinking, Thinking: "thinking", Signature: []byte("signed")}
			if diff := cmp.Diff(want, got); diff != "" {
				t.Fatal(diff)
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			for _, v := range []any{"%%%", true} {
				var got anthropic.Content
				if _, err := got.FromReply(&genai.Reply{Reasoning: "check", Opaque: map[string]any{"signature": v}}); err == nil {
					t.Fatal("accepted invalid signature")
				}
			}
		})
	})
}

// TestOpaqueReplay sends response blocks carried in [genai.Reply.Opaque] back
// after the caller serialized the message.
func TestOpaqueReplay(t *testing.T) {
	t.Parallel()

	want := []anthropic.Content{
		{Type: anthropic.ContentThinking, Thinking: "check", Signature: []byte("sig")},
		{Type: anthropic.ContentRedactedThinking, Data: "encrypted"},
		{Type: anthropic.ContentMCPToolUse, ID: "mcptoolu_1", Name: "echo", ServerName: "echo", Input: map[string]jsontext.Value{"text": jsontext.Value(`"hi"`)}},
		{Type: anthropic.ContentMCPToolResult, ToolUseID: "mcptoolu_1", IsError: true, ServerName: "echo", Content: anthropic.Contents{{Type: anthropic.ContentText, Text: "hi"}}},
	}
	for _, mode := range []string{"sync", "stream"} {
		t.Run(mode, func(t *testing.T) {
			t.Parallel()

			var msg genai.Message
			if mode == "sync" {
				for i := range want {
					replies, err := want[i].To()
					if err != nil {
						t.Fatal(err)
					}
					msg.Replies = append(msg.Replies, replies...)
				}
			} else {
				chunks := make([]anthropic.ChatStreamChunkResponse, 0, 9)
				for _, body := range []string{
					`{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"check"}}`,
					`{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"c2ln"}}`,
					`{"type":"content_block_stop","index":0}`,
					`{"type":"content_block_start","index":1,"content_block":{"type":"redacted_thinking","data":"encrypted"}}`,
					`{"type":"content_block_stop","index":1}`,
					`{"type":"content_block_start","index":2,"content_block":{"type":"mcp_tool_use","id":"mcptoolu_1","name":"echo","server_name":"echo","input":{"text":"hi"}}}`,
					`{"type":"content_block_stop","index":2}`,
					`{"type":"content_block_start","index":3,"content_block":{"type":"mcp_tool_result","tool_use_id":"mcptoolu_1","is_error":true,"server_name":"echo","content":[{"type":"text","text":"hi"}]}}`,
					`{"type":"content_block_stop","index":3}`,
				} {
					var c anthropic.ChatStreamChunkResponse
					if err := json.Unmarshal([]byte(body), &c); err != nil {
						t.Fatal(err)
					}
					chunks = append(chunks, c)
				}
				seq, finish := anthropic.ProcessStream(slices.Values(chunks))
				for f := range seq {
					if err := msg.Accumulate(&f); err != nil {
						t.Fatal(err)
					}
				}
				if _, _, err := finish(); err != nil {
					t.Fatal(err)
				}
			}
			b, err := json.Marshal(msg)
			if err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(b, &msg); err != nil {
				t.Fatal(err)
			}
			got := make([]anthropic.Content, len(msg.Replies))
			for i := range msg.Replies {
				if _, err := got[i].FromReply(&msg.Replies[i]); err != nil {
					t.Fatal(err)
				}
			}
			if diff := cmp.Diff(want, got); diff != "" {
				t.Fatal(diff)
			}
		})
	}
}
