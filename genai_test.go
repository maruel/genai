// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Test helpers and utilities.

package genai

import (
	"bytes"
	"context"
	jsonv1 "encoding/json"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"

	"github.com/maruel/genai/internal/bb"
)

func TestUsage(t *testing.T) {
	t.Parallel()

	t.Run("String", func(t *testing.T) {
		t.Parallel()

		u := Usage{
			InputTokens:           10,
			InputCachedTokens:     5,
			InputCacheWriteTokens: 3,
			ReasoningTokens:       15,
			OutputTokens:          20,
			TotalTokens:           10 + 5 + 15 + 20,
			ContextTokens:         100,
			ContextWindow:         1000,
			Limits: []RateLimit{
				{
					Type:      Requests,
					Period:    PerMinute,
					Limit:     100,
					Remaining: 99,
				},
				{
					Type:      Tokens,
					Period:    PerDay,
					Limit:     10000,
					Remaining: 9980,
				},
			},
		}
		want := "in: 10 (cached 5, written 3), reasoning: 15, out: 20, total: 50, context: 100/1000, requests (minute): 99/100, tokens (day): 9980/10000"
		if got := u.String(); got != want {
			t.Fatalf("Usage.String()\nwant %q\ngot  %q", want, got)
		}
	})
	t.Run("Add", func(t *testing.T) {
		t.Parallel()

		u1 := Usage{
			InputTokens:           10,
			InputCachedTokens:     5,
			InputCacheWriteTokens: 1,
			ReasoningTokens:       15,
			OutputTokens:          20,
			TotalTokens:           50,
			ContextTokens:         100,
			ContextWindow:         1000,
			Cost:                  Cost{Total: 0.25, Currency: "USD"},
		}
		u2 := Usage{
			InputTokens:           20,
			InputCachedTokens:     10,
			InputCacheWriteTokens: 2,
			ReasoningTokens:       30,
			OutputTokens:          40,
			TotalTokens:           100,
			ContextTokens:         200,
			ContextWindow:         2000,
			Cost:                  Cost{Total: 0.5, Currency: "USD"},
		}
		expected := Usage{
			InputTokens:           30,
			InputCachedTokens:     15,
			InputCacheWriteTokens: 3,
			ReasoningTokens:       45,
			OutputTokens:          60,
			TotalTokens:           150,
			ContextTokens:         100,
			ContextWindow:         1000,
			Cost:                  Cost{Total: 0.75, Currency: "USD"},
		}
		u1.Add(&u2)
		if diff := cmp.Diff(expected, u1); diff != "" {
			t.Fatalf("Usage.Add() mismatch (-want +got):\n%s", diff)
		}
	})
	t.Run("Validate", func(t *testing.T) {
		t.Parallel()

		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			u := Usage{InputTokens: 100, InputCachedTokens: 30, InputCacheWriteTokens: 20, ReasoningTokens: 5, OutputTokens: 10, TotalTokens: 110}
			if err := u.Validate(); err != nil {
				t.Fatal(err)
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			for name, u := range map[string]Usage{
				"cache":     {InputTokens: 10, InputCachedTokens: 8, InputCacheWriteTokens: 3},
				"reasoning": {InputTokens: 10, ReasoningTokens: 6, OutputTokens: 5, TotalTokens: 15},
				"total":     {InputTokens: 10, OutputTokens: 5, TotalTokens: 16},
			} {
				t.Run(name, func(t *testing.T) {
					t.Parallel()

					if err := u.Validate(); err == nil {
						t.Fatal("expected error")
					}
				})
			}
		})
	})
	t.Run("InputCacheMissTokens", func(t *testing.T) {
		t.Parallel()

		// Cache writes are misses: they were not served from the cache.
		u := Usage{InputTokens: 100, InputCachedTokens: 30, InputCacheWriteTokens: 20}
		if got := u.InputCacheMissTokens(); got != 70 {
			t.Fatalf("InputCacheMissTokens() = %d, want 70", got)
		}
	})
}

func TestCost(t *testing.T) {
	t.Parallel()

	t.Run("Amount", func(t *testing.T) {
		t.Parallel()

		if got := (Cost{Total: 0.5, Input: 0.1}).Amount(); got != 0.5 {
			t.Fatalf("Amount() = %v, want the reported total", got)
		}
		if got := (Cost{Input: 0.25, Output: 0.5, CacheRead: 0.125}).Amount(); got != 0.875 {
			t.Fatalf("Amount() = %v, want the summed breakdown", got)
		}
	})
	t.Run("IsZero", func(t *testing.T) {
		t.Parallel()

		if !(Cost{}).IsZero() {
			t.Fatal("zero Cost is not zero")
		}
		if (Cost{Total: 0.01}).IsZero() {
			t.Fatal("Cost with an amount is zero")
		}
	})
	t.Run("Add", func(t *testing.T) {
		t.Parallel()

		c := Cost{Input: 0.1, Output: 0.2, Total: 0.3, Currency: "USD"}
		got := c.Add(Cost{Input: 0.4, Output: 0.5, Total: 0.9, Currency: "EUR"})
		want := Cost{Input: 0.5, Output: 0.7, Total: 1.2, Currency: "USD"}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Fatalf("Cost.Add() mismatch (-want +got):\n%s", diff)
		}
	})
	t.Run("String", func(t *testing.T) {
		t.Parallel()

		u := Usage{InputTokens: 1, Cost: Cost{Total: 0.0125, Currency: "USD"}}
		if got, want := u.String(), "in: 1 (cached 0), reasoning: 0, out: 0, total: 0, cost: 0.0125 USD"; got != want {
			t.Fatalf("Usage.String() = %q, want %q", got, want)
		}
	})
}

func TestMessages(t *testing.T) {
	t.Parallel()

	t.Run("Validate", func(t *testing.T) {
		t.Parallel()

		t.Run("chronology", func(t *testing.T) {
			t.Parallel()

			call := func(id string) Message {
				return Message{Replies: []Reply{{ToolCall: ToolCall{ID: id, Name: "task_status", Arguments: `{}`}}}}
			}
			result := func(id string) Message {
				return Message{ToolCallResults: []ToolCallResult{{ID: id, Name: "task_status", Result: id}}}
			}
			for _, tc := range []struct {
				name string
				msgs Messages
			}{
				{"out of order", Messages{call("A"), NewTextMessage("Actually task 7"), call("B"), result("B"), result("A")}},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()

					if err := tc.msgs.Validate(); err != nil {
						t.Fatal(err)
					}
				})
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			tests := []struct {
				name   string
				in     Messages
				errMsg string
			}{
				{
					name: "Invalid messages",
					in: Messages{
						{Requests: []Request{{Text: "Hi", Doc: Doc{Filename: "hi.txt"}}}},
						{Requests: []Request{{}}},
					},
					errMsg: "message #0: request #0: field Doc can't be used along Text\nmessage #1: request #0: an empty Request is invalid",
				},
			}
			for _, tt := range tests {
				t.Run(tt.name, func(t *testing.T) {
					t.Parallel()

					if err := tt.in.Validate(); err == nil || err.Error() != tt.errMsg {
						t.Fatalf("error mismatch\nwant %q\ngot  %q", tt.errMsg, err)
					}
				})
			}
		})
	})
}

func TestMessage(t *testing.T) {
	t.Parallel()

	tests := []struct {
		in            Message
		wantString    string
		wantReasoning string
	}{
		{
			in: Message{
				Requests: []Request{
					{Text: "Hello"},
					{Doc: Doc{Filename: "document.txt", Src: strings.NewReader("document content")}},
				},
			},
			wantString: "Hello",
		},
		{
			in: Message{
				Replies: []Reply{
					{Text: "I can help with that"},
					{ToolCall: ToolCall{Name: "tool", Arguments: "{}"}},
					{Reasoning: "thinking"},
				},
			},
			wantString:    "I can help with that",
			wantReasoning: "thinking",
		},
	}
	t.Run("String", func(t *testing.T) {
		t.Parallel()

		for i, tt := range tests {
			t.Run(strconv.Itoa(i), func(t *testing.T) {
				t.Parallel()

				if got := tt.in.String(); got != tt.wantString {
					t.Fatalf("String mismatch\nwant %q\ngot  %q", tt.wantString, got)
				}
			})
		}
	})
	t.Run("Reasoning", func(t *testing.T) {
		t.Parallel()

		for i, tt := range tests {
			t.Run(strconv.Itoa(i), func(t *testing.T) {
				t.Parallel()

				if got := tt.in.Reasoning(); got != tt.wantReasoning {
					t.Fatalf("Reasoning mismatch\nwant %q\ngot  %q", tt.wantReasoning, got)
				}
			})
		}
	})
	t.Run("Validate", func(t *testing.T) {
		t.Parallel()

		t.Run("error", func(t *testing.T) {
			t.Parallel()

			tests := []struct {
				name   string
				in     Message
				errMsg string
			}{
				{
					name: "both request and tool call results",
					in: Message{
						Requests:        []Request{{Text: "request"}},
						ToolCallResults: []ToolCallResult{{Name: "tool", Result: "result"}},
					},
					errMsg: "exactly one of Request, Reply or ToolCallResults must be set",
				},
				{
					name: "reply containing doc and tool calls",
					in: Message{
						Replies: []Reply{
							{
								Doc:      Doc{Filename: "file.txt", Src: strings.NewReader("content")},
								ToolCall: ToolCall{Name: "tool", Arguments: "{}"},
							},
						},
					},
					errMsg: "reply #0: field ToolCall can't be used along Doc",
				},
				{
					name: "assistant with reply and tool calls",
					in: Message{
						Replies: []Reply{{Text: "I'll call a tool", ToolCall: ToolCall{Name: "tool", Arguments: "{}"}}},
					},
					errMsg: "reply #0: field ToolCall can't be used along Text",
				},
			}
			for _, tt := range tests {
				t.Run(tt.name, func(t *testing.T) {
					t.Parallel()

					if err := tt.in.Validate(); err == nil || err.Error() != tt.errMsg {
						t.Fatalf("error mismatch\nwant %q\ngot  %q", tt.errMsg, err)
					}
				})
			}
		})
	})
	t.Run("JSON interoperability", func(t *testing.T) {
		t.Parallel()

		const data = `{"request":[{"doc":{"filename":"note.txt","bytes":"aGVsbG8="}}]}`
		for _, name := range []string{"v1 to v2", "v2 to v1"} {
			t.Run(name, func(t *testing.T) {
				t.Parallel()

				var m Message
				var b []byte
				var err error
				if name == "v1 to v2" {
					if err = jsonv1.Unmarshal([]byte(data), &m); err != nil {
						t.Fatal(err)
					}
					b, err = json.Marshal(&m)
				} else {
					if err = json.Unmarshal([]byte(data), &m); err != nil {
						t.Fatal(err)
					}
					b, err = jsonv1.Marshal(&m)
				}
				if err != nil {
					t.Fatal(err)
				}
				if string(b) != data {
					t.Fatalf("got %s, want %s", b, data)
				}
			})
		}
	})
	t.Run("Decode", func(t *testing.T) {
		t.Parallel()

		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			m := Message{Replies: []Reply{{Text: "{\"key\": \"value\"}"}}}
			var got struct{ Key string }
			if err := m.Decode(&got); err != nil {
				t.Fatal(err)
			}
			if got.Key != "value" {
				t.Fatalf("got %q, want value", got.Key)
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			tests := []struct {
				name   string
				in     Message
				errMsg string
			}{
				{
					name:   "Invalid JSON message",
					in:     Message{Replies: []Reply{{Text: "invalid"}}},
					errMsg: "invalid character 'i' looking for beginning of value",
				},
				{
					name: "Invalid DecodeAs",
					in: Message{
						Replies: []Reply{{Doc: Doc{Src: strings.NewReader("document content")}}},
					},
					errMsg: "only text messages can be decoded as JSON, can't decode {\"reply\":[{\"doc\":{\"bytes\":\"ZG9jdW1lbnQgY29udGVudA==\"}}]}",
				},
			}
			for _, tt := range tests {
				t.Run(tt.name, func(t *testing.T) {
					t.Parallel()

					if err := tt.in.Decode(new(string)); err == nil || !strings.Contains(err.Error(), tt.errMsg) {
						t.Fatalf("error mismatch\nwant %q\ngot  %q", tt.errMsg, err)
					}
				})
			}
		})
	})
	t.Run("UnmarshalJSONFrom", func(t *testing.T) {
		t.Parallel()

		t.Run("error", func(t *testing.T) {
			t.Parallel()

			testUnmarshalErrors[Message](t, []unmarshalErrorCase{
				{
					name:   "Unknown field",
					in:     `{"request": [{"text": "Hi"}], "unknown_field": "value"}`,
					errMsg: "unknown object member name \"unknown_field\"",
				},
				{
					name:   "User with User field",
					in:     `{"user": "joe", "request": [{"text": "Hi"}]}`,
					errMsg: "field User: not supported yet",
				},
			})
		})
	})
	t.Run("Accumulate", func(t *testing.T) {
		t.Parallel()

		tests := []struct {
			name     string
			message  Message
			fragment Reply
			want     Message
		}{
			{
				name:     "Signed reasoning boundaries",
				message:  Message{Replies: []Reply{{Reasoning: "first", Opaque: map[string]any{"signature": "first"}}}},
				fragment: Reply{Reasoning: "second", Opaque: map[string]any{"signature": "second"}},
				want:     Message{Replies: []Reply{{Reasoning: "first", Opaque: map[string]any{"signature": "first"}}, {Reasoning: "second", Opaque: map[string]any{"signature": "second"}}}},
			},
			{
				name:     "Signed text after text",
				message:  Message{Replies: []Reply{{Text: "first"}}},
				fragment: Reply{Text: "second", Opaque: map[string]any{"signature": "signed"}},
				want:     Message{Replies: []Reply{{Text: "first"}, {Text: "second", Opaque: map[string]any{"signature": "signed"}}}},
			},
			{
				name:     "Text after signed text",
				message:  Message{Replies: []Reply{{Text: "first", Opaque: map[string]any{"signature": "signed"}}}},
				fragment: Reply{Text: "second"},
				want:     Message{Replies: []Reply{{Text: "first", Opaque: map[string]any{"signature": "signed"}}, {Text: "second"}}},
			},
			{
				name: "Document",
				fragment: Reply{
					Doc: Doc{
						Filename: "document.txt",
						Src:      &bb.BytesBuffer{D: []byte("document content")},
					},
				},
				want: Message{
					Replies: []Reply{{Doc: Doc{Filename: "document.txt", Src: &bb.BytesBuffer{D: []byte("document content")}}}},
				},
			},
			{
				name:     "Add thinking to existing reasoning",
				message:  Message{Replies: []Reply{{Reasoning: "I think "}}},
				fragment: Reply{Reasoning: "therefore I am"},
				want:     Message{Replies: []Reply{{Reasoning: "I think therefore I am"}}},
			},
			{
				name:     "Join assistant text",
				message:  Message{Replies: []Reply{{Text: "Hello"}}},
				fragment: Reply{Text: " world"},
				want:     Message{Replies: []Reply{{Text: "Hello world"}}},
			},
			{
				name:     "Tool then text",
				message:  Message{Replies: []Reply{{ToolCall: ToolCall{Name: "tool"}}}},
				fragment: Reply{Text: "No"},
				want: Message{
					// Merge together.
					Replies: []Reply{
						{ToolCall: ToolCall{Name: "tool"}},
						{Text: "No"},
					},
				},
			},
			{
				name:     "Tool then tool",
				message:  Message{Replies: []Reply{{ToolCall: ToolCall{Name: "tool"}}}},
				fragment: Reply{ToolCall: ToolCall{Name: "tool2"}},
				want: Message{
					// Merge together.
					Replies: []Reply{
						{ToolCall: ToolCall{Name: "tool"}},
						{ToolCall: ToolCall{Name: "tool2"}},
					},
				},
			},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				t.Parallel()

				message := tt.message
				if err := message.Accumulate(&tt.fragment); err != nil {
					t.Fatalf("unexpected error: %v", err)
				}
				if diff := cmp.Diff(tt.want, message); diff != "" {
					t.Fatalf("unexpected result: %s", diff)
				}
			})
		}
	})
	t.Run("DoToolCalls", func(t *testing.T) {
		t.Parallel()

		type calculateInput struct {
			A int `json:"a"`
			B int `json:"b"`
		}

		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			ctx := t.Context()
			tool := ToolDef{
				Name:        "calculator",
				Description: "A calculator tool",
				Callback: func(ctx context.Context, input *calculateInput) (string, error) {
					return strconv.Itoa(input.A + input.B), nil
				},
			}

			msg := Message{
				Replies: []Reply{
					{ToolCall: ToolCall{ID: "call1", Name: "calculator", Arguments: `{"a": 5, "b": 3}`}},
				},
			}

			result, err := msg.DoToolCalls(ctx, []ToolDef{tool})
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}

			expected := Message{
				ToolCallResults: []ToolCallResult{
					{
						ID:     "call1",
						Name:   "calculator",
						Result: "8",
					},
				},
			}

			if diff := cmp.Diff(expected, result); diff != "" {
				t.Fatalf("DoToolCalls() mismatch (-want +got):\n%s", diff)
			}
		})

		t.Run("tool not found", func(t *testing.T) {
			t.Parallel()

			ctx := t.Context()
			tool := ToolDef{
				Name:        "calculator",
				Description: "A calculator tool",
				Callback: func(ctx context.Context, input *calculateInput) (string, error) {
					return strconv.Itoa(input.A + input.B), nil
				},
			}

			msg := Message{
				Replies: []Reply{
					{ToolCall: ToolCall{ID: "call1", Name: "nonexistent", Arguments: `{"a": 5, "b": 3}`}},
				},
			}

			_, err := msg.DoToolCalls(ctx, []ToolDef{tool})
			if err == nil {
				t.Fatal("expected error, got nil")
			}

			if !strings.Contains(err.Error(), "failed to find tool named \"nonexistent\"") {
				t.Fatalf("unexpected error message: %v", err)
			}
		})

		t.Run("no tool calls", func(t *testing.T) {
			t.Parallel()

			ctx := t.Context()
			msg := Message{
				Replies: []Reply{{Text: "Hello"}},
			}

			result, err := msg.DoToolCalls(ctx, []ToolDef{})
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}

			// Should return a zero message
			if !result.IsZero() {
				t.Fatalf("expected zero message, got: %+v", result)
			}
		})
	})
}

func TestRequest(t *testing.T) {
	t.Parallel()

	t.Run("UnmarshalJSONFrom", func(t *testing.T) {
		t.Parallel()

		t.Run("error", func(t *testing.T) {
			t.Parallel()

			testUnmarshalErrors[Request](t, []unmarshalErrorCase{
				{
					name:   "Document without filename",
					in:     `{"doc":{"bytes": "SGVsbG8="}}`,
					errMsg: "field Filename is required with Src when not implementing Name()",
				},
			})
		})
	})
}

func TestReply(t *testing.T) {
	t.Parallel()

	t.Run("Validate", func(t *testing.T) {
		t.Parallel()

		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			tests := []struct {
				name string
				in   Reply
			}{
				{
					name: "citations",
					in: Reply{
						Citation: Citation{
							StartIndex: 15,
							EndIndex:   20,
							Sources:    []CitationSource{{ID: "doc1", Type: CitationDocument}},
						},
					},
				},
			}
			for _, tt := range tests {
				t.Run(tt.name, func(t *testing.T) {
					t.Parallel()

					if err := tt.in.Validate(); err != nil {
						t.Fatalf("unexpected error: %q", err)
					}
				})
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			tests := []struct {
				name   string
				in     Reply
				errMsg string
			}{
				{
					name: "citations with reasoning",
					in: Reply{
						Reasoning: "reasoning",
						Citation:  Citation{CitedText: "reasoning"},
					},
					errMsg: "field Reasoning can't be used along Citation",
				},
				{
					name: "text with citations",
					in: Reply{
						Text: "The capital is Paris.",
						Citation: Citation{
							StartIndex: 15,
							EndIndex:   20,
							Sources:    []CitationSource{{ID: "doc1", Type: CitationDocument}},
						},
					},
					errMsg: "field Citation can't be used along Text",
				},
			}
			for _, tt := range tests {
				t.Run(tt.name, func(t *testing.T) {
					t.Parallel()

					if err := tt.in.Validate(); err == nil || err.Error() != tt.errMsg {
						t.Fatalf("error mismatch\nwant %q\ngot  %q", tt.errMsg, err)
					}
				})
			}
		})
	})
	t.Run("UnmarshalJSONFrom", func(t *testing.T) {
		t.Parallel()

		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			tests := []struct {
				name string
				in   string
				want Reply
			}{
				{
					name: "Reasoning content",
					in:   `{"reasoning": "Let me think about this"}`,
					want: Reply{Reasoning: "Let me think about this"},
				},
			}
			for _, tt := range tests {
				t.Run(tt.name, func(t *testing.T) {
					t.Parallel()

					var got Reply
					if err := json.Unmarshal([]byte(tt.in), &got, json.RejectUnknownMembers(true)); err != nil {
						t.Fatalf("unexpected error: %v", err)
					}
					// For Document comparison, read the content since we can't directly compare io.ReadSeeker
					if tt.want.Doc.Src != nil {
						wantData, _ := io.ReadAll(tt.want.Doc.Src)
						gotData, _ := io.ReadAll(got.Doc.Src)
						if !bytes.Equal(wantData, gotData) {
							t.Fatalf("Document content mismatch: want %q, got %q", string(wantData), string(gotData))
						}
						// Reset Document field for comparison
						tt.want.Doc.Src = nil
						got.Doc.Src = nil
					}
					if diff := cmp.Diff(tt.want, got); diff != "" {
						t.Fatalf("Reply mismatch (-want +got):\n%s", diff)
					}
				})
			}
		})

		t.Run("error", func(t *testing.T) {
			t.Parallel()

			testUnmarshalErrors[Reply](t, []unmarshalErrorCase{
				{
					name:   "Text and Reasoning together",
					in:     `{"text": "Hello", "reasoning": "Let me think"}`,
					errMsg: "field Reasoning can't be used along Text",
				},
				{
					name:   "Document without filename",
					in:     `{"doc":{"bytes": "SGVsbG8="}}`,
					errMsg: "field Filename is required with Src when not implementing Name()",
				},
				{
					name:   "Empty content",
					in:     `{}`,
					errMsg: "an empty Reply is invalid",
				},
			})
		})
	})

	t.Run("GoString", func(t *testing.T) {
		t.Parallel()

		r := Reply{Text: "Hello"}
		got := r.GoString()
		// Just check that it returns a valid JSON string
		if !strings.HasPrefix(got, "{") || !strings.HasSuffix(got, "}") {
			t.Fatalf("GoString() = %q, want JSON object", got)
		}
	})
}

func TestToolCall(t *testing.T) {
	t.Parallel()

	t.Run("Call", func(t *testing.T) {
		t.Parallel()

		type CalculateInput struct {
			A int `json:"a"`
			B int `json:"b"`
		}

		t.Run("preserves legacy callback argument types", func(t *testing.T) {
			t.Parallel()

			type input struct {
				Value    any
				Duration time.Duration
				Raw      jsonv1.RawMessage
			}
			tc := ToolCall{Name: "inspect", Arguments: `{"value":null,"value":[9007199254740993],"duration":1000,"raw":{"ok":true}}`}
			if err := tc.Validate(); err != nil {
				t.Fatal(err)
			}
			tool := ToolDef{
				Name:        "inspect",
				Description: "Inspect the callback arguments",
				Callback: func(_ context.Context, in *input) (string, error) {
					if diff := cmp.Diff([]any{jsonv1.Number("9007199254740993")}, in.Value); diff != "" {
						t.Errorf("value mismatch (-want +got):\n%s", diff)
					}
					if in.Duration != time.Microsecond || string(in.Raw) != `{"ok":true}` {
						t.Errorf("got duration %s and raw value %s", in.Duration, in.Raw)
					}
					return "ok", nil
				},
			}
			if err := tool.Validate(); err != nil {
				t.Fatal(err)
			}
			if got, err := tc.Call(t.Context(), []ToolDef{tool}); err != nil || got != "ok" {
				t.Fatalf("Call() = %q, %v", got, err)
			}
		})

		t.Run("with callback returning error", func(t *testing.T) {
			t.Parallel()

			ctx := t.Context()
			errorTool := ToolDef{
				Name:        "errorTool",
				Description: "A tool that returns an error",
				Callback: func(ctx context.Context, input *CalculateInput) (string, error) {
					return "operation failed", errors.New("intentional error from callback")
				},
			}
			if err := errorTool.Validate(); err != nil {
				t.Fatal(err)
			}

			tc := ToolCall{
				ID:        "call5",
				Name:      "errorTool",
				Arguments: `{"a": 5, "b": 3}`,
			}
			if err := tc.Validate(); err != nil {
				t.Fatal(err)
			}

			result, err := tc.Call(ctx, []ToolDef{errorTool})
			if err == nil {
				t.Fatal("expected error, got nil")
			}
			if err.Error() != "intentional error from callback" {
				t.Fatalf("unexpected error message: got %q, want %q", err.Error(), "intentional error from callback")
			}
			if result != "operation failed" {
				t.Fatalf("unexpected result: got %q, want %q", result, "operation failed")
			}
		})

		t.Run("with invalid arguments", func(t *testing.T) {
			t.Parallel()

			ctx := t.Context()
			structTool := ToolDef{
				Name:        "calculateTool",
				Description: "A tool that performs a calculation",
				Callback: func(ctx context.Context, input *CalculateInput) (string, error) {
					t.Error("unexpected call")
					return fmt.Sprintf("%d + %d = %d", input.A, input.B, input.A+input.B), nil
				},
			}
			if err := structTool.Validate(); err != nil {
				t.Fatal(err)
			}

			tc := ToolCall{
				ID:        "call4",
				Name:      "calculateTool",
				Arguments: `{"a": "not an integer", "b": 3}`,
			}
			if err := tc.Validate(); err != nil {
				t.Fatal(err)
			}

			result, err := tc.Call(ctx, []ToolDef{structTool})
			if err == nil {
				t.Fatalf("expected error, got nil")
			}
			if want := ""; result != want {
				t.Fatal(result)
			}
		})
	})
	t.Run("UnmarshalJSONFrom", func(t *testing.T) {
		t.Parallel()

		t.Run("error", func(t *testing.T) {
			t.Parallel()

			testUnmarshalErrors[ToolCall](t, []unmarshalErrorCase{
				{
					name:   "Invalid arguments JSON",
					in:     `{"name": "tool", "arguments": "invalid json"}`,
					errMsg: "failed to decode tool call arguments \"invalid json\": invalid character 'i' looking for beginning of value",
				},
				{
					name:   "Missing both ID and name",
					in:     `{"arguments": "{}"}`,
					errMsg: "at least one of field ID or Name is required",
				},
			})
		})
	})
}

func TestToolCallResult(t *testing.T) {
	t.Parallel()

	t.Run("UnmarshalJSONFrom", func(t *testing.T) {
		t.Parallel()

		t.Run("error", func(t *testing.T) {
			t.Parallel()

			testUnmarshalErrors[ToolCallResult](t, []unmarshalErrorCase{
				{
					name:   "Unknown field",
					in:     `{"name": "tool", "result": "success", "unknown_field": "value"}`,
					errMsg: "unknown object member name \"unknown_field\"",
				},
				{
					name:   "Missing both ID and name",
					in:     `{"result": "success"}`,
					errMsg: "at least one of field ID or Name is required",
				},
				{
					name:   "Missing result",
					in:     `{"name": "tool"}`,
					errMsg: "field Result: required",
				},
			})
		})
	})
}

func TestCitation(t *testing.T) {
	t.Parallel()

	t.Run("Validate", func(t *testing.T) {
		t.Parallel()

		t.Run("error", func(t *testing.T) {
			t.Parallel()

			tests := []struct {
				name   string
				in     Citation
				errMsg string
			}{
				{
					name: "negative start index",
					in: Citation{
						StartIndex: -1,
						EndIndex:   10,
					},
					errMsg: "start index must be non-negative, got -1",
				},
				{
					name: "invalid citation source",
					in: Citation{
						Sources: []CitationSource{{}},
					},
					errMsg: "source 0: citation source must have either ID or URL",
				},
				{
					name: "end index equal to start",
					in: Citation{
						StartIndex: 10,
						EndIndex:   10,
					},
					errMsg: "end index (10) must be greater than start index (10)",
				},
			}
			for _, tt := range tests {
				t.Run(tt.name, func(t *testing.T) {
					t.Parallel()

					if err := tt.in.Validate(); err == nil || err.Error() != tt.errMsg {
						t.Fatalf("error mismatch\nwant %q\ngot  %q", tt.errMsg, err)
					}
				})
			}
		})
	})
}

func TestCitationSource(t *testing.T) {
	t.Parallel()

	t.Run("IsZero", func(t *testing.T) {
		t.Parallel()

		tests := []struct {
			name string
			in   CitationSource
			want bool
		}{
			{
				name: "with Metadata",
				in:   CitationSource{Metadata: map[string]any{"key": "value"}},
				want: false,
			},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				t.Parallel()

				if got := tt.in.IsZero(); got != tt.want {
					t.Fatalf("CitationSource.IsZero() got = %v, want %v", got, tt.want)
				}
			})
		}
	})
}

func TestResult(t *testing.T) {
	t.Parallel()

	t.Run("Validate", func(t *testing.T) {
		t.Parallel()

		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			tests := []struct {
				name string
				in   Result
			}{
				{
					name: "with logprobs",
					in: Result{
						Message: Message{Replies: []Reply{{Text: "hello"}}},
						Usage:   Usage{FinishReason: FinishedStop},
						Logprobs: [][]Logprob{
							{{Text: "hello", Logprob: -0.5}, {Text: "hi", Logprob: -1.2}},
						},
					},
				},
			}
			for _, tt := range tests {
				t.Run(tt.name, func(t *testing.T) {
					t.Parallel()

					if err := tt.in.Validate(); err != nil {
						t.Fatalf("unexpected error: %q", err)
					}
				})
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			tests := []struct {
				name   string
				in     Result
				errMsg string
			}{
				{
					name:   "empty message",
					in:     Result{},
					errMsg: "at least one of fields Request, Reply or ToolCallsResults is required",
				},
				{
					name: "invalid rate limit",
					in: Result{
						Message: Message{Replies: []Reply{{Text: "hello"}}},
						Usage:   Usage{Limits: []RateLimit{{Type: -1}}},
					},
					errMsg: "limit #0: invalid limit type -1",
				},
				{
					name: "invalid logprob",
					in: Result{
						Message:  Message{Replies: []Reply{{Text: "hello"}}},
						Logprobs: [][]Logprob{{{Logprob: -0.5}}},
					},
					errMsg: "logprob[0][0]: one of ID or Text must be set",
				},
			}
			for _, tt := range tests {
				t.Run(tt.name, func(t *testing.T) {
					t.Parallel()

					if err := tt.in.Validate(); err == nil || err.Error() != tt.errMsg {
						t.Fatalf("error mismatch\nwant %q\ngot  %q", tt.errMsg, err)
					}
				})
			}
		})
	})
}

func TestRateLimit(t *testing.T) {
	t.Parallel()

	t.Run("Validate", func(t *testing.T) {
		t.Parallel()

		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			tests := []struct {
				name string
				in   RateLimit
			}{
				{
					name: "valid with other period",
					in: RateLimit{
						Type:      Tokens,
						Period:    PerOther,
						Limit:     1000,
						Remaining: 500,
						Reset:     time.Now(),
					},
				},
			}
			for _, tt := range tests {
				t.Run(tt.name, func(t *testing.T) {
					t.Parallel()

					if err := tt.in.Validate(); err != nil {
						t.Fatalf("unexpected error: %q", err)
					}
				})
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			now := time.Now()
			tests := []struct {
				name   string
				in     RateLimit
				errMsg string
			}{
				{
					name: "zero limit",
					in: RateLimit{
						Type:      Requests,
						Period:    PerMinute,
						Limit:     0,
						Remaining: 50,
						Reset:     now,
					},
					errMsg: "limit is 0",
				},
				{
					name: "invalid period",
					in: RateLimit{
						Type:      Requests,
						Period:    -1,
						Limit:     100,
						Remaining: 50,
						Reset:     now,
					},
					errMsg: "invalid limit period -1",
				},
				{
					name: "zero reset",
					in: RateLimit{
						Type:      Requests,
						Period:    PerMinute,
						Limit:     100,
						Remaining: 50,
						Reset:     time.Time{},
					},
					errMsg: "reset is 0",
				},
			}
			for _, tt := range tests {
				t.Run(tt.name, func(t *testing.T) {
					t.Parallel()

					if err := tt.in.Validate(); err == nil || err.Error() != tt.errMsg {
						t.Fatalf("error mismatch\nwant %q\ngot  %q", tt.errMsg, err)
					}
				})
			}
		})
	})

	t.Run("String", func(t *testing.T) {
		t.Parallel()

		now := time.Now()
		tests := []struct {
			name string
			in   RateLimit
			want string
		}{
			{
				name: "other period",
				in: RateLimit{
					Type:      Tokens,
					Period:    PerOther,
					Limit:     1000,
					Remaining: 500,
					Reset:     now,
				},
				want: fmt.Sprintf("tokens/%s: 500/1000", now.Format(time.DateTime)),
			},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				t.Parallel()

				if got := tt.in.String(); got != tt.want {
					t.Fatalf("RateLimit.String()\nwant %q\ngot  %q", tt.want, got)
				}
			})
		}
	})
}

func TestDoc(t *testing.T) {
	t.Parallel()

	t.Run("Read", func(t *testing.T) {
		t.Parallel()

		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			for name, src := range map[string]io.ReadSeeker{
				"unseekable exact limit": &nonSeekableReader{reader: strings.NewReader("{}   ")},
			} {
				t.Run(name, func(t *testing.T) {
					t.Parallel()

					d := Doc{Filename: "state.json", Src: src}
					_, data, err := d.Read(5)
					if err != nil || string(data) != "{}   " {
						t.Fatalf("data=%q err=%v", data, err)
					}
					_, data, err = d.Read(5)
					if err != nil || string(data) != "{}   " {
						t.Fatalf("repeat data=%q err=%v", data, err)
					}
				})
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			for name, src := range map[string]io.ReadSeeker{
				"empty source":           strings.NewReader(""),
				"grows after size check": &growingDocumentReader{Reader: strings.NewReader("{}    ")},
			} {
				t.Run(name, func(t *testing.T) {
					t.Parallel()

					d := Doc{Filename: "state.json", Src: src}
					_, data, err := d.Read(5)
					if err == nil || data != nil {
						t.Fatalf("expected size error without truncated data: data=%q err=%v", data, err)
					}
					if d.Src != src {
						t.Fatal("source replaced by a truncated buffer")
					}
				})
			}
			for name, content := range map[string]string{"before limit": "{}", "at limit": "{}   "} {
				t.Run(name+" error", func(t *testing.T) {
					t.Parallel()

					want := errors.New("source failed")
					src := &nonSeekableReader{reader: &documentReadError{Reader: strings.NewReader(content), err: want}}
					d := Doc{Filename: "state.json", Src: src}
					_, data, err := d.Read(5)
					if !errors.Is(err, want) || data != nil || d.Src != src {
						t.Fatalf("source error lost or source replaced: data=%q err=%v", data, err)
					}
				})
			}
			for _, limit := range []int64{0, -1} {
				t.Run(strconv.FormatInt(limit, 10), func(t *testing.T) {
					t.Parallel()

					d := Doc{Filename: "state.json", Src: strings.NewReader("{}")}
					if _, data, err := d.Read(limit); err == nil || data != nil {
						t.Fatalf("invalid limit accepted: data=%q err=%v", data, err)
					}
				})
			}
		})
	})

	t.Run("MIMEType", func(t *testing.T) {
		t.Parallel()

		for name, tc := range map[string]struct {
			doc  Doc
			want string
		}{
			"filename":  {Doc{Filename: "image.jpeg"}, "image/jpeg"},
			"url":       {Doc{URL: "https://example.com/dir/image.png"}, "image/png"},
			"unknown":   {Doc{Filename: "state"}, ""},
			"empty":     {Doc{}, ""},
			"file wins": {Doc{Filename: "image.png", URL: "https://example.com/image.jpeg"}, "image/png"},
		} {
			t.Run(name, func(t *testing.T) {
				t.Parallel()

				if got := tc.doc.MIMEType(); got != tc.want {
					t.Fatalf("MIMEType=%q, want %q", got, tc.want)
				}
			})
		}
	})

	t.Run("Validate", func(t *testing.T) {
		t.Parallel()

		t.Run("error", func(t *testing.T) {
			t.Parallel()

			tests := []struct {
				name   string
				in     Doc
				errMsg string
			}{
				{
					name:   "both src and URL set",
					in:     Doc{Src: strings.NewReader("content"), URL: "https://example.com"},
					errMsg: "field Src and URL are mutually exclusive",
				},
				{
					name:   "filename with path",
					in:     Doc{Filename: "path/to/file.txt", Src: strings.NewReader("content")},
					errMsg: "field Filename must be a valid filename with no path",
				},
			}
			for _, tt := range tests {
				t.Run(tt.name, func(t *testing.T) {
					t.Parallel()

					if err := tt.in.Validate(); err == nil || err.Error() != tt.errMsg {
						t.Fatalf("error mismatch\nwant %q\ngot  %q", tt.errMsg, err)
					}
				})
			}
		})
	})
}

// nonSeekableReader is a reader that doesn't support seeking.
type nonSeekableReader struct {
	reader io.Reader
}

func (nsr *nonSeekableReader) Read(p []byte) (int, error) {
	return nsr.reader.Read(p)
}

func (nsr *nonSeekableReader) Seek(offset int64, whence int) (int64, error) {
	return 0, errors.New("seek not supported")
}

func TestDocUnseekable(t *testing.T) {
	t.Parallel()

	unseekableReader := func(data string) io.ReadSeeker {
		return &nonSeekableReader{reader: strings.NewReader(data)}
	}

	t.Run("MarshalJSON with unseekable input", func(t *testing.T) {
		t.Parallel()

		doc := Doc{
			Filename: "stdin.txt",
			Src:      unseekableReader("test data"),
		}
		data, err := json.Marshal(&doc)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		var dd struct {
			Filename string `json:"filename,omitzero"`
			Bytes    []byte `json:"bytes,omitzero"`
			URL      string `json:"url,omitzero"`
		}
		if err := json.Unmarshal(data, &dd); err != nil {
			t.Fatalf("failed to unmarshal: %v", err)
		}

		if dd.Filename != "stdin.txt" {
			t.Errorf("filename mismatch: want stdin.txt, got %q", dd.Filename)
		}
		if string(dd.Bytes) != "test data" {
			t.Errorf("bytes mismatch: want \"test data\", got %q", string(dd.Bytes))
		}
	})
}

// growingDocumentReader simulates content growing after SeekEnd checks its size.
type growingDocumentReader struct{ *strings.Reader }

func (r *growingDocumentReader) Seek(offset int64, whence int) (int64, error) {
	if whence == io.SeekEnd {
		return 1, nil
	}
	return r.Reader.Seek(offset, whence)
}

// documentReadError reports a genuine source error after its content.
type documentReadError struct {
	*strings.Reader

	err error
}

func (r *documentReadError) Read(b []byte) (int, error) {
	n, err := r.Reader.Read(b)
	if err == io.EOF {
		return n, r.err
	}
	return n, err
}

func TestEmbeddingRequest(t *testing.T) {
	t.Parallel()

	t.Run("Validate", func(t *testing.T) {
		t.Parallel()

		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			for _, tc := range []embeddingRequestCase{
				{"document", EmbeddingRequest{Inputs: []Request{{Doc: Doc{URL: "https://example.com/image.png"}}}}},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()

					if err := tc.in.Validate(); err != nil {
						t.Fatal(err)
					}
				})
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			for _, tc := range []embeddingRequestCase{
				{"missing", EmbeddingRequest{}},
				{"negative dimensions", EmbeddingRequest{Inputs: []Request{{Text: "hello"}}, Dimensions: -1}},
				{"missing source", EmbeddingRequest{Inputs: []Request{{Doc: Doc{Filename: "image.png"}}}}},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()

					if err := tc.in.Validate(); err == nil {
						t.Fatalf("accepted %+v", tc.in)
					}
				})
			}
		})
	})
}

type embeddingRequestCase struct {
	name string
	in   EmbeddingRequest
}

func TestEmbeddingResponse(t *testing.T) {
	t.Parallel()

	t.Run("Validate", func(t *testing.T) {
		t.Parallel()

		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			out := EmbeddingResponse{Embeddings: [][]float32{{2, -3}, {0, 4}}}
			if err := out.Validate(); err != nil {
				t.Fatal(err)
			}
			if out.Embeddings[0][0] != 2 {
				t.Fatal("validation changed vector")
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			for _, tc := range []embeddingResponseErrorCase{
				{"missing", nil}, {"empty", [][]float32{{}}}, {"ragged", [][]float32{{1, 2}, {3}}}, {"zero", [][]float32{{0, 0}}}, {"negative infinity", [][]float32{{float32(math.Inf(-1))}}},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()

					out := EmbeddingResponse{Embeddings: tc.v}
					if err := out.Validate(); err == nil {
						t.Fatal("accepted invalid vectors")
					}
				})
			}
		})
	})
}

type embeddingResponseErrorCase struct {
	name string
	v    [][]float32
}

type unmarshalErrorCase struct {
	name   string
	in     string
	errMsg string
}

// testUnmarshalErrors checks that strict decoding of each input into T fails with errMsg.
func testUnmarshalErrors[T any](t *testing.T, cases []unmarshalErrorCase) {
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			var got T
			if err := json.Unmarshal([]byte(tc.in), &got, json.RejectUnknownMembers(true)); err == nil || !strings.Contains(err.Error(), tc.errMsg) {
				t.Fatalf("error mismatch\nwant %q\ngot  %q", tc.errMsg, err)
			}
		})
	}
}
