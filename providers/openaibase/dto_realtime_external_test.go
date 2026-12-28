// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for OpenAI realtime session update wire types.

package openaibase_test

import (
	"encoding/json/jsontext"
	"encoding/json/v2"
	"testing"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/providers/openaibase"
)

func TestSessionUpdateMessage(t *testing.T) {
	t.Parallel()
	instructions := ""
	tools := openaibase.ToolList{}
	choice := openaibase.ToolChoice{Mode: openaibase.ToolChoiceNone}
	tokens := openaibase.MaxOutputTokens{Value: 12}
	mods := openaibase.Modalities{"text"}
	voice := openaibase.Voice{Name: "marin"}
	audio := openaibase.SessionUpdateAudio{Input: openaibase.SessionUpdateAudioInput{TurnDetection: base.Nullable[openaibase.TurnDetection]{Set: true}}, Output: openaibase.SessionUpdateAudioOutput{Voice: &voice}}
	for _, tc := range []struct {
		name string
		msg  openaibase.SessionUpdateMessage
		want string
	}{
		{
			name: "one field",
			msg:  openaibase.SessionUpdateMessage{Type: openaibase.EventSessionUpdate, Session: &openaibase.SessionUpdate{Instructions: new("hello")}},
			want: `{"type":"session.update","session":{"instructions":"hello"}}`,
		},
		{
			name: "clear and replace",
			msg: openaibase.SessionUpdateMessage{Type: openaibase.EventSessionUpdate, Session: &openaibase.SessionUpdate{
				Instructions:     &instructions,
				Tools:            tools,
				ToolChoice:       choice,
				MaxOutputTokens:  tokens,
				OutputModalities: mods,
				Audio:            audio,
			}},
			want: `{"type":"session.update","session":{"instructions":"","audio":{"input":{"turn_detection":null},"output":{"voice":"marin"}},"max_output_tokens":12,"output_modalities":["text"],"tool_choice":"none","tools":[]}}`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			b, err := json.Marshal(&tc.msg)
			if err != nil {
				t.Fatal(err)
			}
			if string(b) != tc.want {
				t.Fatalf("%s != %s", b, tc.want)
			}
		})
	}
}

func TestSessionUpdateFull(t *testing.T) {
	t.Parallel()
	instructions := "be terse"
	parallel := false
	prompt := openaibase.Prompt{ID: "pmt_1", Version: "1"}
	speed := 1.5
	voice := openaibase.Voice{Name: "marin"}
	truncation := openaibase.Truncation{Strategy: openaibase.TruncationAuto}
	now := base.Nullable[openaibase.Tracing]{Set: true}
	noise := base.Nullable[openaibase.NoiseReduction]{Set: true, Value: &openaibase.NoiseReduction{Type: openaibase.NoiseNearField}}
	transcription := base.Nullable[openaibase.Transcription]{Set: true}
	turn := base.Nullable[openaibase.TurnDetection]{Set: true}
	msg := openaibase.SessionUpdateMessage{EventID: "evt_1", Type: openaibase.EventSessionUpdate, Session: &openaibase.SessionUpdate{
		Type:              openaibase.SessionRealtime,
		Instructions:      &instructions,
		ParallelToolCalls: &parallel,
		Prompt:            &prompt,
		Tracing:           now,
		Audio: openaibase.SessionUpdateAudio{
			Input: openaibase.SessionUpdateAudioInput{
				Format:         openaibase.AudioFormat{Type: openaibase.AudioPCM, Rate: 24000},
				NoiseReduction: noise,
				Transcription:  transcription,
				TurnDetection:  turn,
			},
			Output: openaibase.SessionUpdateAudioOutput{
				Format: openaibase.AudioFormat{Type: openaibase.AudioPCM, Rate: 24000},
				Speed:  &speed,
				Voice:  &voice,
			},
		},
		Include:          []openaibase.IncludeKind{openaibase.IncludeLogprobs},
		MaxOutputTokens:  openaibase.MaxOutputTokens{Value: 128},
		OutputModalities: openaibase.Modalities{"audio"},
		Reasoning:        &openaibase.ReasoningConfig{Effort: openaibase.ReasoningEffortLow},
		ToolChoice:       openaibase.ToolChoice{Mode: openaibase.ToolChoiceAuto},
		Tools:            openaibase.ToolList{{Type: openaibase.ToolFunction, Name: "lookup", Parameters: jsontext.Value(`{"type":"object"}`)}},
		Truncation:       &truncation,
	}}
	b, err := json.Marshal(&msg)
	if err != nil {
		t.Fatal(err)
	}
	want := `{"event_id":"evt_1","type":"session.update","session":{"type":"realtime","instructions":"be terse","parallel_tool_calls":false,"prompt":{"id":"pmt_1","version":"1"},"tracing":null,"audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"noise_reduction":{"type":"near_field"},"transcription":null,"turn_detection":null},"output":{"format":{"type":"audio/pcm","rate":24000},"speed":1.5,"voice":"marin"}},"include":["item.input_audio_transcription.logprobs"],"max_output_tokens":128,"output_modalities":["audio"],"reasoning":{"effort":"low"},"tool_choice":"auto","tools":[{"type":"function","name":"lookup","parameters":{"type":"object"}}],"truncation":"auto"}}`
	if string(b) != want {
		t.Fatalf("%s != %s", b, want)
	}
}

func TestTurnDetection(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		name string
		in   openaibase.TurnDetection
		want string
	}{
		{
			name: "omitted booleans",
			in:   openaibase.TurnDetection{Type: openaibase.TurnServerVAD},
			want: `{"type":"server_vad"}`,
		},
		{
			name: "explicit false booleans and thresholds",
			in: openaibase.TurnDetection{
				Type:              openaibase.TurnServerVAD,
				CreateResponse:    new(false),
				InterruptResponse: new(false),
				Threshold:         new(0.6),
				PrefixPaddingMS:   new(int64(200)),
				SilenceDurationMS: new(int64(400)),
				IdleTimeoutMS:     new(int64(5000)),
			},
			want: `{"type":"server_vad","create_response":false,"interrupt_response":false,"threshold":0.6,"prefix_padding_ms":200,"silence_duration_ms":400,"idle_timeout_ms":5000}`,
		},
		{
			name: "semantic vad",
			in:   openaibase.TurnDetection{Type: openaibase.TurnSemanticVAD, CreateResponse: new(true), Eagerness: openaibase.EagernessHigh},
			want: `{"type":"semantic_vad","create_response":true,"eagerness":"high"}`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			b, err := json.Marshal(&tc.in)
			if err != nil {
				t.Fatal(err)
			}
			if string(b) != tc.want {
				t.Fatalf("%s != %s", b, tc.want)
			}
		})
	}
}

func TestSessionConfig(t *testing.T) {
	t.Parallel()

	t.Run("strict decoding", func(t *testing.T) {
		t.Parallel()

		for _, tc := range []struct {
			name string
			wire string
		}{
			{"voice", `{"audio":{"output":{"voice":{"id":"id","unknown":true}}}}`},
			{"tool_choice", `{"tool_choice":{"type":"function","name":"call","unknown":true}}`},
			{"truncation", `{"truncation":{"type":"retention_ratio","retention_ratio":0.5,"unknown":true}}`},
			{"tracing", `{"tracing":{"workflow_name":"workflow","unknown":true}}`},
			{"allowed_tools", `{"tools":[{"type":"mcp","server_label":"tools","allowed_tools":{"tool_names":["call"],"unknown":true}}]}`},
			{"require_approval", `{"tools":[{"type":"mcp","server_label":"tools","require_approval":{"always":{"tool_names":["call"]},"unknown":true}}]}`},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()

				var out openaibase.SessionConfig
				if err := json.Unmarshal([]byte(tc.wire), &out, json.RejectUnknownMembers(true)); !internal.IsUnknownJSONField(err) {
					t.Fatalf("want unknown field error, got %v", err)
				}
			})
		}
	})
}

func TestToolList(t *testing.T) {
	t.Parallel()
	t.Run("Init", func(t *testing.T) {
		t.Parallel()
		// Calls block the response, so ReadOnly and Async leave the declaration unchanged.
		schema := jsontext.Value(`{"type":"object"}`)
		var l openaibase.ToolList
		if err := l.Init([]genai.RealtimeTool{
			{Name: "sync", Description: "Looks up.", InputSchemaOverride: schema},
			{Name: "hinted", Description: "Looks up.", InputSchemaOverride: schema, ReadOnly: true, Async: true},
		}); err != nil {
			t.Fatal(err)
		}
		b, err := json.Marshal(l)
		if err != nil {
			t.Fatal(err)
		}
		if want := `[{"type":"function","name":"sync","description":"Looks up.","parameters":{"type":"object"}},{"type":"function","name":"hinted","description":"Looks up.","parameters":{"type":"object"}}]`; string(b) != want {
			t.Fatalf("%s != %s", b, want)
		}
	})
}
