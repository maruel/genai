// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the scoreboard table rows.

package main

import (
	"slices"
	"strings"
	"testing"

	"github.com/maruel/genai"
	"github.com/maruel/genai/scoreboard"
)

type summaryProvider struct {
	genai.Provider

	score scoreboard.Score
}

func (*summaryProvider) Name() string { return "test" }

func (*summaryProvider) Capabilities() genai.ProviderCapabilities {
	return genai.ProviderCapabilities{}
}

func (p *summaryProvider) Scoreboard() scoreboard.Score { return p.score }

func TestTableSummaryRow(t *testing.T) {
	t.Parallel()

	chat := []scoreboard.Chat{
		{GenSync: &scoreboard.Functionality{StopSequence: true, WebSearch: true, Tools: scoreboard.Flaky, JSON: true}},
		{GenSync: &scoreboard.Functionality{MaxTokens: true, ToolCallRequired: true, Tools: scoreboard.True, JSONSchema: scoreboard.JSONSchema{Object: scoreboard.True, Array: scoreboard.True}}},
		{GenSync: &scoreboard.Functionality{Seed: true, OutOfOrder: new(scoreboard.True), Tools: scoreboard.True, JSONSchema: scoreboard.JSONSchema{Object: scoreboard.True, Array: scoreboard.True}}},
	}
	for _, order := range [][]int{{0, 1, 2}, {2, 1, 0}, {1, 0, 2}} {
		p := &summaryProvider{score: scoreboard.Score{Chat: []scoreboard.Chat{chat[order[0]], chat[order[1]], chat[order[2]]}}}
		var row tableSummaryRow
		row.initFromScoreboard(p)
		if row.TextFeatures != "🌱📏🛑" || row.Tools != "✅🪨🕸️🔀" || row.JSON != "✅[]" {
			t.Errorf("merge order %v: Text=%q, Tool=%q, JSON=%q; want 🌱📏🛑, ✅🪨🕸️🔀, ✅[]", order, row.TextFeatures, row.Tools, row.JSON)
		}
	}
}

func TestTableRows(t *testing.T) {
	t.Parallel()

	// A model no section measured is one queue entry, and it comes after every
	// measured row. A realtime model queues in the realtime tables instead.
	sb := scoreboard.Score{
		Chat: []scoreboard.Chat{
			{Models: []string{"measured"}, GenSync: &scoreboard.Functionality{}},
			{Models: []string{"sota"}, SOTA: true, GenSync: &scoreboard.Functionality{}},
			{Models: []string{"queued"}},
		},
		Embed:    []scoreboard.Embed{{Models: []string{"queued"}}},
		Realtime: []scoreboard.Realtime{{Models: []string{"audio"}}},
	}
	rows := tableRows(&sb, genai.ProviderCapabilities{})
	got := make([]string, 0, len(rows))
	for _, r := range rows {
		got = append(got, r.Model+" "+r.Mode)
	}
	want := []string{"sota🥇 Sync", "measured Sync", "queued ?"}
	if !slices.Equal(got, want) {
		t.Fatalf("rows:\n%q\nwant:\n%q", got, want)
	}
}

func TestRealtimeTableRows(t *testing.T) {
	t.Parallel()

	audio := map[scoreboard.Modality]scoreboard.ModalCapability{scoreboard.ModalityAudio: {Inline: true}}
	text := map[scoreboard.Modality]scoreboard.ModalCapability{scoreboard.ModalityText: {Inline: true}}
	sb := scoreboard.Score{
		VoiceCatalog: 2150,
		Chat:         []scoreboard.Chat{{Models: []string{"chat"}, GenSync: &scoreboard.Functionality{}}},
		Realtime: []scoreboard.Realtime{
			{Models: []string{"live"}, Reason: true, In: audio, Out: audio, Realtime: &scoreboard.RealtimeFunctionality{
				Tools: scoreboard.True, AsyncTools: true, CancelResponse: true, InputTranscript: scoreboard.InputTranscriptUnrequested,
				Voices: []string{"a", "b"}, InputSampleRate: 16000, OutputSampleRate: 24000, OutputSampleRates: []int{16000, 48000}, ReportTokenUsage: scoreboard.True,
			}},
			{Models: []string{"billed"}, In: audio, Out: audio, Realtime: &scoreboard.RealtimeFunctionality{
				Tools: scoreboard.Flaky, InputTranscript: scoreboard.InputTranscriptRequested, InputTranscriptUsage: true,
				InputSampleRate: 24000, OutputSampleRate: 22050, ReportRateLimits: true, Cost: true, Voices: []string{"a"}, CatalogVoices: true,
			}},
			{Models: []string{"plain"}, In: audio, Out: audio, Realtime: &scoreboard.RealtimeFunctionality{}},
			{Models: []string{"stt"}, In: audio, Out: text, Realtime: &scoreboard.RealtimeFunctionality{
				InputSampleRate: 16000, Transcription: &scoreboard.RealtimeTranscription{Drafts: true, InputLanguage: true, ForcesLanguage: true},
			}},
			{Models: []string{"stt-hint"}, In: audio, Out: text, Realtime: &scoreboard.RealtimeFunctionality{
				Transcription: &scoreboard.RealtimeTranscription{InputLanguage: true},
			}},
			{Models: []string{"refused"}, Refused: "no"},
			{Models: []string{"queued", "live"}},
			{Models: []string{"stt-queued"}, Realtime: &scoreboard.RealtimeFunctionality{Transcription: &scoreboard.RealtimeTranscription{}}},
		},
	}
	conversations, transcriptions := realtimeTableRows(&sb)
	wantConversations := []tableRealtimeRow{
		{Model: "billed", Inputs: "🎤", Outputs: "🎤", Tools: "💨", Cancel: "❌", InputTranscript: "on request💲", Voices: "2150", Rates: "24k/22.05k", RateLimits: "✅", Usage: "💲"},
		{Model: "live🧠", Inputs: "🎤", Outputs: "🎤", Tools: "✅⏳", Cancel: "✅", InputTranscript: "auto", Voices: "2", Rates: "16k/24k (16k, 48k)", RateLimits: "❌", Usage: "✅"},
		{Model: "plain", Inputs: "🎤", Outputs: "🎤", Tools: "❌", Cancel: "❌", InputTranscript: "❌", Voices: "❌", Rates: "❌", RateLimits: "❌", Usage: "❌"},
		{Model: "queued", Inputs: "?", Outputs: "?", Tools: "?", Cancel: "?", InputTranscript: "?", Voices: "?", Rates: "?", RateLimits: "?", Usage: "?"},
	}
	if !slices.Equal(conversations, wantConversations) {
		t.Fatalf("conversations:\n%+v\nwant:\n%+v", conversations, wantConversations)
	}
	wantTranscriptions := []tableTranscriptionRow{
		{Model: "stt", Inputs: "🎤", Outputs: "💬", Drafts: "✅", InputLanguage: "forced", Rate: "16k", RateLimits: "❌", Usage: "❌"},
		{Model: "stt-hint", Inputs: "🎤", Outputs: "💬", Drafts: "❌", InputLanguage: "hint", Rate: "❌", RateLimits: "❌", Usage: "❌"},
		{Model: "stt-queued", Inputs: "?", Outputs: "?", Drafts: "?", InputLanguage: "?", Rate: "?", RateLimits: "?", Usage: "?"},
	}
	if !slices.Equal(transcriptions, wantTranscriptions) {
		t.Fatalf("transcriptions:\n%+v\nwant:\n%+v", transcriptions, wantTranscriptions)
	}
	// The main table keeps no realtime model, measured or queued.
	rows := tableRows(&sb, genai.ProviderCapabilities{})
	got := make([]string, 0, len(rows))
	for _, r := range rows {
		got = append(got, r.Model+" "+r.Mode)
	}
	if want := []string{"chat Sync"}; !slices.Equal(got, want) {
		t.Fatalf("rows:\n%q\nwant:\n%q", got, want)
	}
}

func TestPrintLegend(t *testing.T) {
	t.Parallel()

	// A legend holds only the entries, and sub-entries, whose key its table uses.
	legend := []legendEntry{
		{key: "Tool", text: "Tool: calls", sub: []legendEntry{{key: "⏳", text: "⏳: async"}, {key: "🪨", text: "🪨: forced"}}},
		{key: "Cancel", text: "Cancel: cancels"},
		legendYes,
	}
	var b strings.Builder
	printLegend(&b, "| Tool |\n| ✅⏳ |\n", legend)
	want := "\n<details>\n<summary>‼️ Click here for the legend of columns and symbols</summary>\n\n- Tool: calls\n    - ⏳: async\n- ✅: Implemented and works great\n</details>\n"
	if got := b.String(); got != want {
		t.Fatalf("legend:\n%s\nwant:\n%s", got, want)
	}
}

func TestTableDataRow(t *testing.T) {
	t.Parallel()

	audioText := map[scoreboard.Modality]scoreboard.ModalCapability{
		scoreboard.ModalityAudio: {Inline: true},
		scoreboard.ModalityText:  {Inline: true},
	}
	audio := map[scoreboard.Modality]scoreboard.ModalCapability{scoreboard.ModalityAudio: {Inline: true}}
	t.Run("wire", func(t *testing.T) {
		t.Parallel()

		// A row measured over the WebSocket wire says so; an HTTP row says nothing.
		rows := []tableModelRow{{Mode: "Sync"}}
		markWire(rows, &scoreboard.Row{Wire: scoreboard.WireWebSocket})
		if rows[0].Mode != "SyncWS" {
			t.Fatalf("rows=%+v", rows)
		}
		rows = []tableModelRow{{Mode: "Sync"}}
		markWire(rows, &scoreboard.Row{Wire: scoreboard.WireHTTP})
		if rows[0].Mode != "Sync" {
			t.Fatalf("rows=%+v", rows)
		}
	})
	t.Run("initFromRealtime", func(t *testing.T) {
		t.Parallel()

		s := realtimeRow(audioText, audioText, &scoreboard.RealtimeFunctionality{Tools: scoreboard.True})
		row := tableDataRow{}
		row.initFromRealtime(&s)
		if row.Mode != "Realtime" || row.Tools != "✅" {
			t.Fatalf("row=%+v", row)
		}
		if row.Inputs != "🎤💬" || row.Outputs != "🎤💬" {
			t.Fatalf("row=%+v", row)
		}
	})
	t.Run("audio tool results", func(t *testing.T) {
		t.Parallel()

		s := realtimeRow(audio, audio, &scoreboard.RealtimeFunctionality{Tools: scoreboard.True})
		row := tableDataRow{}
		row.initFromRealtime(&s)
		if row.Tools != "✅" {
			t.Fatalf("row=%+v", row)
		}
	})
	t.Run("usage", func(t *testing.T) {
		t.Parallel()

		s := realtimeRow(audio, audio, &scoreboard.RealtimeFunctionality{Cost: true, ReportRateLimits: true, ReportTokenUsage: scoreboard.True})
		row := tableDataRow{}
		row.initFromRealtime(&s)
		if row.RateLimits != "✅" || row.Usage != "✅💲" {
			t.Fatalf("row=%+v", row)
		}
	})
	t.Run("cost aggregation", func(t *testing.T) {
		t.Parallel()

		for _, tc := range []struct {
			name string
			fs   []scoreboard.Functionality
			want string
		}{
			{"cost only", []scoreboard.Functionality{{Cost: true}}, "💲"},
			{"tokens after cost", []scoreboard.Functionality{{Cost: true}, {ReportTokenUsage: scoreboard.True}}, "✅💲"},
			{"cost after tokens", []scoreboard.Functionality{{ReportTokenUsage: scoreboard.True}, {Cost: true}}, "✅💲"},
			{"repeated cost", []scoreboard.Functionality{{Cost: true}, {Cost: true}}, "💲"},
			{"flaky tokens", []scoreboard.Functionality{{Cost: true, ReportTokenUsage: scoreboard.Flaky}, {}}, "💨💲"},
			{"upgrade tokens", []scoreboard.Functionality{{Cost: true, ReportTokenUsage: scoreboard.Flaky}, {ReportTokenUsage: scoreboard.True}}, "✅💲"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()

				row := tableDataRow{}
				for i := range tc.fs {
					row.initFromScenario(&sectionRow{}, &tc.fs[i])
				}
				if row.Usage != tc.want {
					t.Fatalf("usage=%q, want %q", row.Usage, tc.want)
				}
			})
		}
	})
	t.Run("flaky tools", func(t *testing.T) {
		t.Parallel()

		s := realtimeRow(audio, audio, &scoreboard.RealtimeFunctionality{Tools: scoreboard.Flaky})
		row := tableDataRow{}
		row.initFromRealtime(&s)
		if row.Tools != "💨" {
			t.Fatalf("row=%+v", row)
		}
	})
	t.Run("initFromChat", func(t *testing.T) {
		t.Parallel()

		s := scoreboard.Chat{
			In: audioText, Reason: true,
			Out:     audioText,
			GenSync: &scoreboard.Functionality{Seed: true},
		}
		row := tableDataRow{}
		row.initFromChat(&s, s.GenSync)
		if row.Mode != "Sync🧠" || row.Inputs != "🎤💬" || row.Outputs != "🎤💬" {
			t.Fatalf("row=%+v", row)
		}
	})
	t.Run("initFromEmbed", func(t *testing.T) {
		t.Parallel()

		s := scoreboard.Embed{
			In:    map[scoreboard.Modality]scoreboard.ModalCapability{scoreboard.ModalityText: {Inline: true}},
			Embed: &scoreboard.EmbeddingFunctionality{Cost: true, Dimensions: 2},
		}
		row := tableDataRow{}
		row.initFromEmbed(&s)
		if row.Mode != "Embed" || row.Inputs != "💬" || row.Outputs != "🧬" || row.Usage != "💲" {
			t.Fatalf("row=%+v", row)
		}
	})
}

func realtimeRow(in, out map[scoreboard.Modality]scoreboard.ModalCapability, f *scoreboard.RealtimeFunctionality) scoreboard.Realtime {
	return scoreboard.Realtime{
		In:       in,
		Out:      out,
		Realtime: f,
	}
}
