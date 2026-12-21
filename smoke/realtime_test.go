// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the core realtime smoke probes.

package smoke_test

import (
	"context"
	"errors"
	"net/http"
	"slices"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/coder/websocket"
	"github.com/google/go-cmp/cmp"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal/internaltest"
	"github.com/maruel/genai/internal/realtimetest"
	"github.com/maruel/genai/scoreboard"
	"github.com/maruel/genai/smoke"
)

// fakeRealtimeInfo is the info of a session that reports every capability.
var fakeRealtimeInfo = genai.RealtimeSessionInfo{
	ID:              "fake",
	InputFormat:     genai.AudioFormat{SampleRate: 16000},
	OutputFormat:    genai.AudioFormat{SampleRate: 24000},
	InputModalities: []genai.Modality{genai.ModalityAudio, genai.ModalityImage, genai.ModalityText},
	TurnDetection:   genai.RealtimeTurnManual,
	Capabilities:    genai.RealtimeCapabilities{CancelResponse: true, ToolResults: true, TurnEvents: true},
}

// fakeRateProbes are the output rate probes of a session whose native output
// rate is 24 kHz.
var fakeRateProbes = []smoke.RealtimeProbe{
	smoke.RealtimeProbeOutputRate(8000), smoke.RealtimeProbeOutputRate(16000), smoke.RealtimeProbeOutputRate(22050),
	smoke.RealtimeProbeOutputRate(44100), smoke.RealtimeProbeOutputRate(48000),
}

// fakeCatalogTurn is a one-word spoken reply with its transcript.
var fakeCatalogTurn = []genai.RealtimeEvent{
	{Kind: genai.RealtimeEventTranscriptOutput, Content: genai.RealtimeContent{Text: "Hello."}},
	{Kind: genai.RealtimeEventContentAudio, Content: genai.RealtimeContent{Audio: []byte{1, 0}}},
	{Kind: genai.RealtimeEventGenerationDone},
	{Kind: genai.RealtimeEventTurnDone},
}

// fakeImageTurn is the answer to the image prompt.
var fakeImageTurn = []genai.RealtimeEvent{
	{Kind: genai.RealtimeEventContentText, Content: genai.RealtimeContent{Text: "banana"}},
	{Kind: genai.RealtimeEventGenerationDone},
	{Kind: genai.RealtimeEventTurnDone},
}

// fakeOutputTurn is a complete turn with text and audio output.
var fakeOutputTurn = []genai.RealtimeEvent{
	{Kind: genai.RealtimeEventInputSpeechStart},
	{Kind: genai.RealtimeEventProvider, ProviderEvent: fakeProviderEvent{}},
	{Kind: genai.RealtimeEventContentText, Content: genai.RealtimeContent{Text: "hello"}},
	{Kind: genai.RealtimeEventContentAudio, Content: genai.RealtimeContent{Audio: []byte{1, 0}}},
	{Kind: genai.RealtimeEventGenerationDone},
	{Kind: genai.RealtimeEventTurnDone},
}

// fakeInputTranscript is a transcript of the user's speech with usage of its
// own, as a separately billed transcription model reports.
var fakeInputTranscript = []genai.RealtimeEvent{
	{Kind: genai.RealtimeEventTranscriptInput, Content: genai.RealtimeContent{Text: "Please say the word orange.", Final: true}, Usage: &genai.Usage{InputTokens: 3, OutputTokens: 2, TotalTokens: 5}},
}

// fakeAudioTurn is a turn that produced audio only.
var fakeAudioTurn = []genai.RealtimeEvent{
	{Kind: genai.RealtimeEventContentAudio, Content: genai.RealtimeContent{Audio: []byte{1, 0}}},
}

// fakeToolAnswer is the model's answer after a tool result. It carries both text
// and spoken output; the probe selects the form it expects.
var fakeToolAnswer = []genai.RealtimeEvent{
	{Kind: genai.RealtimeEventContentText, ResponseID: "answer", Content: genai.RealtimeContent{Text: "violet seven"}},
	{Kind: genai.RealtimeEventTranscriptOutput, ResponseID: "answer", Content: genai.RealtimeContent{Text: "violet seven"}},
	{Kind: genai.RealtimeEventContentAudio, ResponseID: "answer", Content: genai.RealtimeContent{Audio: []byte{1, 0}}},
	{Kind: genai.RealtimeEventTurnDone, ResponseID: "answer"},
}

// fakeInterruption is the reply to a cancel that stops the response.
var fakeInterruption = []genai.RealtimeEvent{
	{Kind: genai.RealtimeEventInterrupted},
	{Kind: genai.RealtimeEventTurnDone},
}

// fakeDuplexTurn is a duplex reply: output with no GenerationDone or TurnDone.
var fakeDuplexTurn = []genai.RealtimeEvent{
	{Kind: genai.RealtimeEventContentAudio, Content: genai.RealtimeContent{Audio: []byte{1, 0}}},
	{Kind: genai.RealtimeEventTranscriptOutput, Content: genai.RealtimeContent{Text: "Hello."}},
	{Kind: genai.RealtimeEventUsage, Usage: &genai.Usage{InputTokens: 3, OutputTokens: 2, TotalTokens: 5}},
}

// fakeDuplexToolAnswer is a duplex reply to tool results: filler, then the
// answer split across transcript deltas, with no TurnDone.
var fakeDuplexToolAnswer = []genai.RealtimeEvent{
	{Kind: genai.RealtimeEventTranscriptOutput, Content: genai.RealtimeContent{Text: "One moment. "}},
	{Kind: genai.RealtimeEventContentAudio, Content: genai.RealtimeContent{Audio: []byte{1, 0}}},
	{Kind: genai.RealtimeEventTranscriptOutput, Content: genai.RealtimeContent{Text: "Violet"}},
	{Kind: genai.RealtimeEventTranscriptOutput, Content: genai.RealtimeContent{Text: " seven."}},
}

// fakeProviderEvent is a provider-specific event the runner must ignore.
type fakeProviderEvent struct{}

// RealtimeEventName implements genai.RealtimeProviderEvent.
func (fakeProviderEvent) RealtimeEventName() string { return "fake.event" }

var _ genai.RealtimeProviderEvent = fakeProviderEvent{}

func TestRunRealtime(t *testing.T) {
	t.Parallel()

	t.Run("valid", func(t *testing.T) {
		t.Parallel()

		t.Run("Replay", func(t *testing.T) {
			t.Parallel()

			// A replayed recording does not depend on when audio arrives, so its audio
			// turns skip the playback-speed pacing a live server needs.
			elapsed := func(replay bool) time.Duration {
				var d time.Duration
				synctest.Test(t, func(t *testing.T) {
					f := newFakeRealtimeFactory(t)
					f.info.TurnDetection = genai.RealtimeTurnServer
					f.replay = replay
					// Async tool turns end at once, so the tool probes add no wait.
					f.toolPrompt = fakeAsyncToolCalls
					f.audioTool = fakeAsyncToolCalls
					start := time.Now()
					if _, err := smoke.RunRealtime(t.Context(), f.open); err != nil {
						t.Fatal(err)
					}
					d = time.Since(start)
				})
				return d
			}
			if got := elapsed(true); got != 0 {
				t.Fatalf("replayed recording paced audio for %v", got)
			}
			if got := elapsed(false); got == 0 {
				t.Fatal("live session did not pace audio")
			}
		})
		t.Run("success", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			report, err := smoke.RunRealtime(t.Context(), f.open)
			if err != nil {
				t.Fatal(err)
			}
			if !cmp.Equal(report.Info, fakeRealtimeInfo) {
				t.Fatalf("info=%+v", report.Info)
			}
			want := []smoke.RealtimeProbe{smoke.RealtimeProbeSetup, smoke.RealtimeProbeText, smoke.RealtimeProbeReuse, smoke.RealtimeProbeCancellation, smoke.RealtimeProbeAudio, smoke.RealtimeProbeImage, smoke.RealtimeProbeTools, smoke.RealtimeProbeAudioTool, smoke.RealtimeProbeInputTranscript, fakeRateProbes[0], fakeRateProbes[1], fakeRateProbes[2], fakeRateProbes[3], fakeRateProbes[4], smoke.RealtimeProbeCatalogVoice}
			if got := ranProbes(&report); !slices.Equal(got, want) {
				t.Fatalf("probes=%v, want %v", got, want)
			}
			for _, p := range report.Probes[:4] {
				if p.Skipped {
					t.Fatalf("probe %s skipped: %s", p.Probe, p.Reason)
				}
			}
			for _, p := range []smoke.RealtimeProbeResult{report.Probes[4], report.Probes[7], report.Probes[8]} {
				if !p.Skipped {
					t.Fatalf("probe %s did not skip", p.Probe)
				}
			}
			for _, p := range report.Probes[5:7] {
				if p.Skipped || p.Failed {
					t.Fatalf("probe %s did not pass: %s", p.Probe, p.Reason)
				}
			}
			// The core and image probes open without tools; each tool probe opens a
			// session with tools.
			if len(f.opens) != 4 || len(f.opens[0]) != 0 || len(f.opens[1]) != 0 || len(f.opens[2]) != 1 || len(f.opens[3]) != 1 {
				t.Fatalf("opens=%v", f.opens)
			}
			if tool := f.opens[2][0]; tool.Name == "" || tool.Validate() != nil {
				t.Fatalf("tool=%+v", tool)
			}
			if len(f.sessions) != 4 {
				t.Fatalf("sessions=%d", len(f.sessions))
			}
			sent := f.sessions[0].Sent
			if len(sent) != 4 {
				t.Fatalf("sent=%v", sent)
			}
			for _, in := range sent[:2] {
				if v, ok := in.(genai.RealtimeInputContent); !ok || !v.Generate {
					t.Fatalf("input=%v", in)
				}
			}
			if v, ok := sent[2].(genai.RealtimeInputContent); !ok || !v.Generate {
				t.Fatalf("cancel prompt=%v", sent[2])
			}
			if v, ok := sent[3].(genai.RealtimeCancel); !ok || v.ResponseID != "" {
				t.Fatalf("cancel=%v", sent[3])
			}
			toolSent := f.sessions[2].Sent
			text, ok := toolSent[0].(genai.RealtimeInputContent)
			if len(toolSent) != 2 || !ok || !text.Generate {
				t.Fatalf("tool sent=%v", toolSent)
			}
			results, ok := toolSent[1].(genai.RealtimeInputContent)
			if !ok || !results.Generate {
				t.Fatalf("tool sent=%v", toolSent)
			}
			if want := []genai.ToolCallResult{{ID: "call_1", Name: f.opens[2][0].Name, Result: `{"code":"violet seven"}`}}; !slices.Equal(results.ToolResults, want) {
				t.Fatalf("results=%v, want %v", results.ToolResults, want)
			}
			imageSent, ok := f.sessions[1].Sent[0].(genai.RealtimeInputContent)
			if len(f.sessions[1].Sent) != 1 || !ok || imageSent.Doc.GetFilename() != "image.jpg" || !imageSent.Generate {
				t.Fatalf("image sent=%v", f.sessions[1].Sent)
			}
		})

		t.Run("usage", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.text = []genai.RealtimeEvent{
				{Kind: genai.RealtimeEventContentText, ResponseID: "r1", Content: genai.RealtimeContent{Text: "hello"}},
				{Kind: genai.RealtimeEventUsage, ResponseID: "r1", Usage: &genai.Usage{InputTokens: 10, OutputTokens: 2, TotalTokens: 12, ServiceTier: "standard"}},
				{Kind: genai.RealtimeEventUsage, ResponseID: "r1", Usage: &genai.Usage{InputTokens: 10, OutputTokens: 2, TotalTokens: 12}},
				{Kind: genai.RealtimeEventUsage, ResponseID: "r2", Usage: &genai.Usage{InputTokens: 3, OutputTokens: 1, TotalTokens: 4}},
				{Kind: genai.RealtimeEventUsage, ResponseID: "r3", Usage: &genai.Usage{Limits: []genai.RateLimit{{Type: genai.Tokens, Period: genai.PerOther, Limit: 10, Remaining: 9, Reset: time.Unix(1, 0)}}}},
				{Kind: genai.RealtimeEventUsage, ResponseID: "r4", Usage: &genai.Usage{Limits: []genai.RateLimit{{Type: genai.Tokens, Period: genai.PerOther, Limit: 20, Remaining: 19, Reset: time.Unix(2, 0)}}}},
				{Kind: genai.RealtimeEventGenerationDone},
				{Kind: genai.RealtimeEventTurnDone},
			}
			report, err := smoke.RunRealtime(t.Context(), f.open)
			if err != nil {
				t.Fatal(err)
			}
			if u := report.Usage; u.InputTokens != 13 || u.OutputTokens != 3 || u.TotalTokens != 16 || u.ServiceTier != "standard" || len(u.Limits) != 1 || u.Limits[0].Limit != 20 {
				t.Fatalf("usage=%+v", u)
			}
		})

		t.Run("audio", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.info.Capabilities.AudioCommit = true
			f.audioTool = fakeToolCalls
			report, err := smoke.RunRealtime(t.Context(), f.open)
			if err != nil {
				t.Fatal(err)
			}
			want := []smoke.RealtimeProbe{smoke.RealtimeProbeSetup, smoke.RealtimeProbeText, smoke.RealtimeProbeReuse, smoke.RealtimeProbeCancellation, smoke.RealtimeProbeAudio, smoke.RealtimeProbeImage, smoke.RealtimeProbeTools, smoke.RealtimeProbeAudioTool, smoke.RealtimeProbeInputTranscript, fakeRateProbes[0], fakeRateProbes[1], fakeRateProbes[2], fakeRateProbes[3], fakeRateProbes[4], smoke.RealtimeProbeCatalogVoice}
			if got := ranProbes(&report); !slices.Equal(got, want) {
				t.Fatalf("probes=%v, want %v", got, want)
			}
			// The last session requests input transcription and measures it.
			if len(f.sessions) != 5 {
				t.Fatalf("sessions=%d", len(f.sessions))
			}
			if r := probeResult(t, &report, smoke.RealtimeProbeInputTranscript); r.Skipped || r.Failed || report.InputTranscriptUnrequested || !report.InputTranscriptRequested || !report.InputTranscriptUsage {
				t.Fatalf("input transcript %+v, report %+v", r, report)
			}
			sent := f.sessions[0].Sent
			lastAudio, ok := sent[len(sent)-1].(genai.RealtimeInputContent)
			if len(sent) < 4 || len(audioChunks(sent)) == 0 || !ok || !lastAudio.Commit || !lastAudio.Generate {
				t.Fatalf("audio inputs=%v", sent)
			}
			toolSent := f.sessions[2].Sent
			if len(toolSent) != 2 {
				t.Fatalf("text tool inputs=%v", toolSent)
			}
			if _, ok := toolSent[0].(genai.RealtimeInputContent); !ok {
				t.Fatalf("text tool inputs=%v", toolSent)
			}
			if _, ok := toolSent[1].(genai.RealtimeInputContent); !ok {
				t.Fatalf("text tool inputs=%v", toolSent)
			}
			audioToolSent := f.sessions[3].Sent
			if len(audioToolSent) < 4 || len(audioChunks(audioToolSent)) == 0 {
				t.Fatalf("audio tool inputs=%v", audioToolSent)
			}
			lastAudio, ok = audioToolSent[len(audioToolSent)-2].(genai.RealtimeInputContent)
			if !ok || !lastAudio.Commit || !lastAudio.Generate {
				t.Fatalf("audio tool inputs=%v", audioToolSent)
			}
			if _, ok := audioToolSent[len(audioToolSent)-1].(genai.RealtimeInputContent); !ok {
				t.Fatalf("audio tool inputs=%v", audioToolSent)
			}
		})

		t.Run("audio tool gates second session", func(t *testing.T) {
			t.Parallel()

			for name, mutate := range map[string]func(*genai.RealtimeSessionInfo){
				"no audio": func(i *genai.RealtimeSessionInfo) {
					i.Capabilities.AudioCommit = false
				},
				"no tools": func(i *genai.RealtimeSessionInfo) { i.Capabilities.ToolResults = false },
			} {
				t.Run(name, func(t *testing.T) {
					t.Parallel()

					f := newFakeRealtimeFactory(t)
					f.audioTool = fakeToolCalls
					second := fakeRealtimeInfo
					mutate(&second)
					f.secondInfo = &second
					report, err := smoke.RunRealtime(t.Context(), f.open)
					if err != nil {
						t.Fatal(err)
					}
					if p := probeResult(t, &report, smoke.RealtimeProbeAudioTool); !p.Skipped {
						t.Fatalf("audio tool probe ran: %+v", p)
					}
				})
			}
		})

		t.Run("audio tool requires spoken output", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.info.Capabilities.AudioCommit = true
			f.audioTool = fakeToolCalls
			f.audioToolResults = []genai.RealtimeEvent{
				{Kind: genai.RealtimeEventTranscriptOutput, ResponseID: "answer", Content: genai.RealtimeContent{Text: "violet seven"}},
				{Kind: genai.RealtimeEventTurnDone, ResponseID: "answer"},
			}
			report, err := smoke.RunRealtime(t.Context(), f.open)
			if err != nil {
				t.Fatal(err)
			}
			p := probeResult(t, &report, smoke.RealtimeProbeAudioTool)
			if !p.Failed || !strings.Contains(p.Reason, "spoken output") {
				t.Fatalf("audio tool probe=%+v", p)
			}
		})

		t.Run("audio tool checks transcript", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.info.Capabilities.AudioCommit = true
			f.audioTool = fakeToolCalls
			f.audioToolResults = []genai.RealtimeEvent{
				{Kind: genai.RealtimeEventTranscriptOutput, ResponseID: "answer", Content: genai.RealtimeContent{Text: "something else"}},
				{Kind: genai.RealtimeEventContentAudio, ResponseID: "answer", Content: genai.RealtimeContent{Audio: []byte{1, 0}}},
				{Kind: genai.RealtimeEventTurnDone, ResponseID: "answer"},
			}
			report, err := smoke.RunRealtime(t.Context(), f.open)
			if err != nil {
				t.Fatal(err)
			}
			p := probeResult(t, &report, smoke.RealtimeProbeAudioTool)
			if !p.Failed || !strings.Contains(p.Reason, "does not contain") {
				t.Fatalf("audio tool probe=%+v", p)
			}
		})

		t.Run("audio tool accepts the code as digits", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.info.Capabilities.AudioCommit = true
			f.audioTool = fakeToolCalls
			f.audioToolResults = []genai.RealtimeEvent{
				{Kind: genai.RealtimeEventTranscriptOutput, ResponseID: "answer", Content: genai.RealtimeContent{Text: "Violet 7."}},
				{Kind: genai.RealtimeEventContentAudio, ResponseID: "answer", Content: genai.RealtimeContent{Audio: []byte{1, 0}}},
				{Kind: genai.RealtimeEventTurnDone, ResponseID: "answer"},
			}
			report, err := smoke.RunRealtime(t.Context(), f.open)
			if err != nil {
				t.Fatal(err)
			}
			if p := probeResult(t, &report, smoke.RealtimeProbeAudioTool); p.Failed || p.Skipped {
				t.Fatalf("audio tool probe=%+v", p)
			}
		})

		t.Run("audio tool uses its own audio capability", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			second := fakeRealtimeInfo
			second.Capabilities.AudioCommit = true
			f.secondInfo = &second
			f.audioTool = fakeToolCalls
			report, err := smoke.RunRealtime(t.Context(), f.open)
			if err != nil {
				t.Fatal(err)
			}
			if p := probeResult(t, &report, smoke.RealtimeProbeAudioTool); p.Skipped {
				t.Fatalf("audio tool probe skipped: %s", p.Reason)
			}
		})

		t.Run("tool fallback skips audio tool", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.toolErr = &base.ErrNotSupported{Options: []string{"RealtimeOptionTools"}}
			f.audioTool = fakeToolCalls
			report, err := smoke.RunRealtime(t.Context(), f.open)
			if err != nil {
				t.Fatal(err)
			}
			if len(f.sessions) != 2 {
				t.Fatalf("sessions=%d", len(f.sessions))
			}
			for _, p := range report.Probes {
				if p.Probe == smoke.RealtimeProbeAudioTool && !p.Skipped {
					t.Fatalf("audio tool probe ran: %+v", p)
				}
			}
		})

		t.Run("rejected tool setup fails the tool probes", func(t *testing.T) {
			t.Parallel()

			// A server error rejecting the setup is not a refusal: skipping it
			// would hide a malformed request behind an unsupported capability.
			f := newFakeRealtimeFactory(t)
			f.toolErr = errors.New("missing required parameter")
			report, err := smoke.RunRealtime(t.Context(), f.open)
			if err != nil {
				t.Fatal(err)
			}
			for _, probe := range []smoke.RealtimeProbe{smoke.RealtimeProbeTools, smoke.RealtimeProbeAudioTool} {
				if p := probeResult(t, &report, probe); !p.Failed || p.Skipped {
					t.Fatalf("%s: %+v", probe, p)
				}
			}
		})

		t.Run("async tool turn ends before the result", func(t *testing.T) {
			t.Parallel()

			synctest.Test(t, func(t *testing.T) {
				f := newFakeRealtimeFactory(t)
				f.info.Capabilities.AudioCommit = true
				f.toolPrompt = fakeAsyncToolCalls
				f.audioTool = fakeAsyncToolCalls
				report, err := smoke.RunRealtime(t.Context(), f.open)
				if err != nil {
					t.Fatal(err)
				}
				if !report.AsyncToolTurnEnded || report.AsyncToolTurnHeld {
					t.Fatalf("report %+v", report)
				}
				// The async tool is declared to every tool session.
				for i, tools := range f.opens {
					if len(tools) != 0 && !tools[0].Async {
						t.Fatalf("session %d tools %+v", i, tools)
					}
				}
			})
		})
		t.Run("sync tool turn waits for the result", func(t *testing.T) {
			t.Parallel()

			// The turn stays open past the wait, so the result is sent into it.
			synctest.Test(t, func(t *testing.T) {
				f := newFakeRealtimeFactory(t)
				f.info.Capabilities.AudioCommit = true
				f.audioTool = fakeToolCalls
				start := time.Now()
				report, err := smoke.RunRealtime(t.Context(), f.open)
				if err != nil {
					t.Fatal(err)
				}
				if report.AsyncToolTurnEnded || !report.AsyncToolTurnHeld {
					t.Fatalf("report %+v", report)
				}
				if time.Since(start) == 0 {
					t.Fatal("the probe sent the result without waiting")
				}
			})
		})
		t.Run("replayed sync tool turn needs no wait", func(t *testing.T) {
			t.Parallel()

			synctest.Test(t, func(t *testing.T) {
				f := newFakeRealtimeFactory(t)
				f.info.Capabilities.AudioCommit = true
				f.audioTool = fakeToolCalls
				f.replay = true
				start := time.Now()
				report, err := smoke.RunRealtime(t.Context(), f.open)
				if err != nil {
					t.Fatal(err)
				}
				if report.AsyncToolTurnEnded || !report.AsyncToolTurnHeld {
					t.Fatalf("report %+v", report)
				}
				if d := time.Since(start); d != 0 {
					t.Fatalf("replay waited %s", d)
				}
			})
		})
		t.Run("output rates", func(t *testing.T) {
			t.Parallel()

			// Each other rate opens one session; a refused rate costs no session.
			f := newFakeRealtimeFactory(t)
			f.outputRates = []int{16000, 48000}
			report, err := smoke.RunRealtime(t.Context(), f.open)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(report.OutputSampleRates, f.outputRates) {
				t.Fatalf("output rates=%v", report.OutputSampleRates)
			}
			if !slices.Equal(f.rateProbes, []int{8000, 16000, 22050, 44100, 48000}) || len(f.rateSessions) != 2 {
				t.Fatalf("rate probes=%v sessions=%d", f.rateProbes, len(f.rateSessions))
			}
			if r := probeResult(t, &report, smoke.RealtimeProbeOutputRate(8000)); !r.Skipped || r.Failed {
				t.Fatalf("8000: %+v", r)
			}
			if r := probeResult(t, &report, smoke.RealtimeProbeOutputRate(16000)); r.Skipped || r.Failed {
				t.Fatalf("16000: %+v", r)
			}
			v, ok := f.rateSessions[0].Sent[0].(genai.RealtimeInputContent)
			if len(f.rateSessions[0].Sent) != 1 || !ok || !v.Generate || v.Text != "Say hello. Use only one word." {
				t.Fatalf("sent=%v", f.rateSessions[0].Sent)
			}
		})
		t.Run("catalog voice", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.catalogTurn = fakeCatalogTurn
			report, err := smoke.RunRealtime(t.Context(), f.open)
			if err != nil {
				t.Fatal(err)
			}
			if r := probeResult(t, &report, smoke.RealtimeProbeCatalogVoice); r.Skipped || r.Failed {
				t.Fatalf("catalog voice %+v", r)
			}
			if !report.CatalogVoiceSpoke || f.catalogSession == nil {
				t.Fatalf("report %+v", report)
			}
		})
		t.Run("catalog voice without transcript", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.catalogTurn = fakeCatalogTurn[1:]
			report, err := smoke.RunRealtime(t.Context(), f.open)
			if err != nil {
				t.Fatal(err)
			}
			if r := probeResult(t, &report, smoke.RealtimeProbeCatalogVoice); !r.Failed || report.CatalogVoiceSpoke {
				t.Fatalf("catalog voice %+v", r)
			}
		})
		t.Run("catalog voice refused", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			report, err := smoke.RunRealtime(t.Context(), f.open)
			if err != nil {
				t.Fatal(err)
			}
			if r := probeResult(t, &report, smoke.RealtimeProbeCatalogVoice); !r.Skipped || f.catalogSession != nil {
				t.Fatalf("catalog voice %+v", r)
			}
		})
		t.Run("output rate without audio", func(t *testing.T) {
			t.Parallel()

			// A session that accepts the rate and answers in text alone fails the
			// probe, not the run.
			f := newFakeRealtimeFactory(t)
			f.outputRates = []int{16000}
			f.text = fakeImageTurn
			f.reuse = fakeImageTurn
			report, err := smoke.RunRealtime(t.Context(), f.open)
			if err != nil {
				t.Fatal(err)
			}
			if r := probeResult(t, &report, smoke.RealtimeProbeOutputRate(16000)); !r.Failed || !strings.Contains(r.Reason, "without audio") {
				t.Fatalf("16000: %+v", r)
			}
			if len(report.OutputSampleRates) != 0 {
				t.Fatalf("output rates=%v", report.OutputSampleRates)
			}
		})
		t.Run("output rate of a text session", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.info.OutputFormat = genai.AudioFormat{}
			report, err := smoke.RunRealtime(t.Context(), f.open)
			if err != nil {
				t.Fatal(err)
			}
			if len(f.rateProbes) != 0 {
				t.Fatalf("rate probes=%v", f.rateProbes)
			}
			want := smoke.RealtimeProbeOutputRate(8000)
			if r := probeResult(t, &report, want); !r.Skipped {
				t.Fatalf("8000: %+v", r)
			}
		})
		t.Run("input transcript unrequested", func(t *testing.T) {
			t.Parallel()

			// A transcript in a session that did not ask for one settles the fact; no
			// session requests it.
			f := newFakeRealtimeFactory(t)
			f.info.Capabilities.AudioCommit = true
			f.audioTool = fakeToolCalls
			f.audio = slices.Concat(fakeInputTranscript[:1:1], fakeOutputTurn)
			f.audio[0].Usage = nil
			report, err := smoke.RunRealtime(t.Context(), f.open)
			if err != nil {
				t.Fatal(err)
			}
			if r := probeResult(t, &report, smoke.RealtimeProbeInputTranscript); !r.Skipped || len(f.sessions) != 4 {
				t.Fatalf("input transcript %+v, sessions=%d", r, len(f.sessions))
			}
			if !report.InputTranscriptUnrequested || report.InputTranscriptRequested || report.InputTranscriptUsage {
				t.Fatalf("report %+v", report)
			}
		})
		t.Run("input transcript final after the turn", func(t *testing.T) {
			t.Parallel()

			// OpenAI can finish the response before the transcription model; the
			// probe waits for the final transcript that carries the usage.
			f := newFakeRealtimeFactory(t)
			f.info.Capabilities.AudioCommit = true
			f.audioTool = fakeToolCalls
			f.inputTranscript = []genai.RealtimeEvent{{Kind: genai.RealtimeEventTranscriptInput, Content: genai.RealtimeContent{Text: "Please"}}}
			f.lateInputTranscript = fakeInputTranscript
			report, err := smoke.RunRealtime(t.Context(), f.open)
			if err != nil {
				t.Fatal(err)
			}
			if r := probeResult(t, &report, smoke.RealtimeProbeInputTranscript); r.Failed || r.Skipped {
				t.Fatalf("input transcript %+v", r)
			}
			if !report.InputTranscriptRequested || !report.InputTranscriptUsage {
				t.Fatalf("report %+v", report)
			}
		})
		t.Run("input transcript missing", func(t *testing.T) {
			t.Parallel()

			// A session that accepts the request but sends no transcript fails the
			// probe after the wait, not the run.
			synctest.Test(t, func(t *testing.T) {
				f := newFakeRealtimeFactory(t)
				f.info.Capabilities.AudioCommit = true
				f.audioTool = fakeToolCalls
				f.inputTranscript = nil
				report, err := smoke.RunRealtime(t.Context(), f.open)
				if err != nil {
					t.Fatal(err)
				}
				if r := probeResult(t, &report, smoke.RealtimeProbeInputTranscript); !r.Failed || report.InputTranscriptRequested {
					t.Fatalf("input transcript %+v", r)
				}
			})
		})
		t.Run("audio tool queued completion", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.info.Capabilities.AudioCommit = true
			f.audioTool = func(tool string) []genai.RealtimeEvent {
				return append(fakeToolCalls(tool), genai.RealtimeEvent{Kind: genai.RealtimeEventTurnDone, ResponseID: "call_response"})
			}
			report, err := smoke.RunRealtime(t.Context(), f.open)
			if err != nil {
				t.Fatal(err)
			}
			if len(f.sessions) != 5 {
				t.Fatalf("sessions=%d", len(f.sessions))
			}
			if got := ranProbes(&report); !slices.Contains(got, smoke.RealtimeProbeTools) || !slices.Contains(got, smoke.RealtimeProbeAudioTool) {
				t.Fatalf("probes=%v", got)
			}
		})

		t.Run("audio tool answer within tool-call response", func(t *testing.T) {
			t.Parallel()

			// Gemini Live keeps one turn across the tool round trip, so the answer
			// carries the tool-call response ID.
			f := newFakeRealtimeFactory(t)
			f.info.Capabilities.AudioCommit = true
			f.audioTool = fakeToolCalls
			f.audioToolResults = []genai.RealtimeEvent{
				{Kind: genai.RealtimeEventTranscriptOutput, ResponseID: "call_response", Content: genai.RealtimeContent{Text: "violet seven"}},
				{Kind: genai.RealtimeEventContentAudio, ResponseID: "call_response", Content: genai.RealtimeContent{Audio: []byte{1, 0}}},
				{Kind: genai.RealtimeEventTurnDone, ResponseID: "call_response"},
			}
			report, err := smoke.RunRealtime(t.Context(), f.open)
			if err != nil {
				t.Fatal(err)
			}
			if r := probeResult(t, &report, smoke.RealtimeProbeAudioTool); r.Skipped || r.Failed {
				t.Fatalf("probe audio_tool=%+v", r)
			}
		})

		t.Run("manual audio requires commit", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.audioTool = fakeToolCalls
			second := fakeRealtimeInfo
			second.Capabilities.AudioCommit = true
			f.secondInfo = &second
			report, err := smoke.RunRealtime(t.Context(), f.open)
			if err != nil {
				t.Fatal(err)
			}
			if p := probeResult(t, &report, smoke.RealtimeProbeAudio); !p.Skipped {
				t.Fatalf("audio probe ran: %+v", p)
			}
			if p := probeResult(t, &report, smoke.RealtimeProbeAudioTool); p.Skipped {
				t.Fatalf("audio tool probe skipped: %s", p.Reason)
			}
		})

		t.Run("multiple tool calls", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.toolPrompt = func(tool string) []genai.RealtimeEvent {
				return []genai.RealtimeEvent{
					{Kind: genai.RealtimeEventContentToolCalls, Content: genai.RealtimeContent{ToolCalls: []genai.ToolCall{
						{ID: "call_2", Name: tool, Arguments: "{}"},
						{ID: "call_1", Name: tool, Arguments: "{}"},
					}}},
					{Kind: genai.RealtimeEventGenerationDone},
				}
			}
			if _, err := smoke.RunRealtime(t.Context(), f.open); err != nil {
				t.Fatal(err)
			}
			results := internaltest.AssertType[genai.RealtimeInputContent](t, f.sessions[2].Sent[1])
			want := []genai.ToolCallResult{
				{ID: "call_2", Name: f.opens[2][0].Name, Result: `{"code":"violet seven"}`},
				{ID: "call_1", Name: f.opens[2][0].Name, Result: `{"code":"violet seven"}`},
			}
			if !slices.Equal(results.ToolResults, want) {
				t.Fatalf("results=%v, want %v", results.ToolResults, want)
			}
		})

		t.Run("filler before tool call", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.toolPrompt = func(tool string) []genai.RealtimeEvent {
				// A non-blocking provider may finish a filler utterance before it
				// emits the tool call.
				return append([]genai.RealtimeEvent{
					{Kind: genai.RealtimeEventContentAudio, Content: genai.RealtimeContent{Audio: []byte{0, 0}}},
					{Kind: genai.RealtimeEventGenerationDone},
				}, fakeToolCalls(tool)...)
			}
			report, err := smoke.RunRealtime(t.Context(), f.open)
			if err != nil {
				t.Fatal(err)
			}
			if r := probeResult(t, &report, smoke.RealtimeProbeTools); r.Skipped {
				t.Fatalf("probe tools=%+v", report.Probes)
			}
		})

		t.Run("queued tool turn done", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			// The provider queues the tool-call turn's TurnDone after the call, so the
			// run must not require output from the turn answering the results.
			f.toolPrompt = func(tool string) []genai.RealtimeEvent {
				return append(fakeToolCalls(tool), genai.RealtimeEvent{Kind: genai.RealtimeEventTurnDone, ResponseID: "call_response"})
			}
			report, err := smoke.RunRealtime(t.Context(), f.open)
			if err != nil {
				t.Fatal(err)
			}
			if r := probeResult(t, &report, smoke.RealtimeProbeTools); r.Skipped {
				t.Fatalf("probe tools=%+v", report.Probes)
			}
		})

		t.Run("image refusal", func(t *testing.T) {
			t.Parallel()

			for name, turn := range map[string][]genai.RealtimeEvent{
				"provider error": {{Kind: genai.RealtimeEventError, Error: &genai.RealtimeError{Code: "invalid_request", Message: "image input is not supported"}}},
				"wrong answer":   {{Kind: genai.RealtimeEventContentText, Content: genai.RealtimeContent{Text: "apple"}}, {Kind: genai.RealtimeEventGenerationDone}, {Kind: genai.RealtimeEventTurnDone}},
			} {
				t.Run(name, func(t *testing.T) {
					t.Parallel()

					f := newFakeRealtimeFactory(t)
					f.image = turn
					report, err := smoke.RunRealtime(t.Context(), f.open)
					if err != nil {
						t.Fatal(err)
					}
					if r := probeResult(t, &report, smoke.RealtimeProbeImage); !r.Failed || r.Reason == "" {
						t.Fatalf("probe image=%+v", r)
					}
				})
			}
		})

		t.Run("skipped capabilities", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.info.Capabilities = genai.RealtimeCapabilities{TurnEvents: true}
			f.info.InputModalities = []genai.Modality{genai.ModalityAudio, genai.ModalityText}
			report, err := smoke.RunRealtime(t.Context(), f.open)
			if err != nil {
				t.Fatal(err)
			}
			for _, p := range []smoke.RealtimeProbe{smoke.RealtimeProbeTools, smoke.RealtimeProbeCancellation, smoke.RealtimeProbeImage} {
				if r := probeResult(t, &report, p); !r.Skipped || r.Reason == "" {
					t.Fatalf("probe %s=%+v", p, report.Probes)
				}
			}
			if len(f.sessions) != 3 {
				t.Fatalf("sessions=%d", len(f.sessions))
			}
			if sent := f.sessions[0].Sent; len(sent) != 2 {
				t.Fatalf("sent=%v", sent)
			}
		})

		t.Run("audio only", func(t *testing.T) {
			t.Parallel()

			// A full-duplex session with turn events: speech in, speech out, async
			// tools, no cancellation.
			f := newFakeRealtimeFactory(t)
			f.info.InputModalities = []genai.Modality{genai.ModalityAudio, genai.ModalityImage}
			f.info.TurnDetection = genai.RealtimeTurnDuplex
			f.info.Capabilities = genai.RealtimeCapabilities{ToolResults: true, TurnEvents: true}
			f.audioTool = fakeAsyncToolCalls
			// Duplex output audio streams before the transcript that marks speech.
			f.catalogTurn = slices.Concat(fakeAudioTurn, fakeCatalogTurn)
			// Replay skips the playback-speed pacing of duplex audio.
			f.replay = true
			report, err := smoke.RunRealtime(t.Context(), f.open)
			if err != nil {
				t.Fatal(err)
			}
			want := []smoke.RealtimeProbe{smoke.RealtimeProbeSetup, smoke.RealtimeProbeText, smoke.RealtimeProbeCancellation, smoke.RealtimeProbeAudio, smoke.RealtimeProbeReuse, smoke.RealtimeProbeImage, smoke.RealtimeProbeTools, smoke.RealtimeProbeAudioTool, smoke.RealtimeProbeInputTranscript, fakeRateProbes[0], fakeRateProbes[1], fakeRateProbes[2], fakeRateProbes[3], fakeRateProbes[4], smoke.RealtimeProbeCatalogVoice}
			if got := ranProbes(&report); !slices.Equal(got, want) {
				t.Fatalf("probes=%v, want %v", got, want)
			}
			for _, p := range []smoke.RealtimeProbe{smoke.RealtimeProbeText, smoke.RealtimeProbeCancellation} {
				if r := probeResult(t, &report, p); !r.Skipped {
					t.Fatalf("probe %s=%+v", p, r)
				}
			}
			for _, p := range []smoke.RealtimeProbe{smoke.RealtimeProbeAudio, smoke.RealtimeProbeReuse, smoke.RealtimeProbeImage, smoke.RealtimeProbeAudioTool, smoke.RealtimeProbeCatalogVoice} {
				if r := probeResult(t, &report, p); r.Skipped || r.Failed {
					t.Fatalf("probe %s=%+v", p, r)
				}
			}
			for i, in := range f.sessions[0].Sent {
				if v, ok := in.(genai.RealtimeInputContent); !ok || v.Audio == nil {
					t.Fatalf("setup input %d=%v, want audio only", i, in)
				}
			}
			if !report.CatalogVoiceSpoke || !report.AsyncToolTurnEnded {
				t.Fatalf("report=%+v", report)
			}
		})

		t.Run("skipped session tools", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.toolErr = &base.ErrNotSupported{Options: []string{"RealtimeOptionTools"}}
			report, err := smoke.RunRealtime(t.Context(), f.open)
			if err != nil {
				t.Fatal(err)
			}
			if r := probeResult(t, &report, smoke.RealtimeProbeTools); !r.Skipped || r.Reason == "" {
				t.Fatalf("probe tools=%+v", report.Probes)
			}
			if len(f.opens) != 4 || len(f.opens[0]) != 0 || len(f.opens[1]) != 0 || len(f.opens[2]) != 1 || len(f.opens[3]) != 1 {
				t.Fatalf("opens=%v", f.opens)
			}
			if len(f.sessions) != 2 {
				t.Fatalf("sessions=%d", len(f.sessions))
			}
			sent := f.sessions[0].Sent
			if len(sent) != 4 {
				t.Fatalf("sent=%v", sent)
			}
			if _, ok := sent[2].(genai.RealtimeInputContent); !ok {
				t.Fatalf("sent=%v", sent)
			}
			if _, ok := sent[3].(genai.RealtimeCancel); !ok {
				t.Fatalf("sent=%v", sent)
			}
		})

		t.Run("duplex", func(t *testing.T) {
			t.Parallel()

			// A live and a replayed run measure the same; only the live one paces
			// its audio. The duplex windows are not shortened: synctest runs them in
			// virtual time.
			run := func(replay bool) (smoke.RealtimeReport, *fakeRealtimeFactory, time.Duration) {
				var report smoke.RealtimeReport
				var f *fakeRealtimeFactory
				var d time.Duration
				synctest.Test(t, func(t *testing.T) {
					f = newFakeDuplexFactory(t)
					f.replay = replay
					start := time.Now()
					var err error
					if report, err = smoke.RunRealtime(t.Context(), f.open); err != nil {
						t.Fatal(err)
					}
					d = time.Since(start)
				})
				return report, f, d
			}
			live, f, liveElapsed := run(false)
			replay, _, replayElapsed := run(true)
			if !cmp.Equal(live, replay) {
				t.Fatalf("live and replayed reports differ: %s", cmp.Diff(live, replay))
			}
			for _, p := range live.Probes {
				// The factory refuses every other output rate.
				wantSkip := p.Probe.OutputRate() != 0
				if p.Failed || p.Skipped != wantSkip {
					t.Fatalf("probe %+v", p)
				}
			}
			// A session without TurnEvents has no turn to hold or end around a tool call.
			if !live.InputTranscriptRequested || !live.CatalogVoiceSpoke || live.Usage.TotalTokens == 0 || live.AsyncToolTurnEnded || live.AsyncToolTurnHeld {
				t.Fatalf("report %+v", live)
			}
			sent := f.sessions[0].Sent
			chunks := audioChunks(sent)
			for _, in := range sent {
				if v, ok := in.(genai.RealtimeInputContent); ok && v.Audio != nil && (v.Commit || v.Generate) {
					t.Fatalf("duplex audio committed: %+v", v)
				}
			}
			if last := chunks[len(chunks)-1]; slices.ContainsFunc(last, func(b byte) bool { return b != 0 }) {
				t.Fatal("audio does not end with silence")
			}
			// Audio is paced in 100 ms chunks, with no wait after the last chunk of
			// each send: the core, input transcript and audio tool sessions' audio
			// turns, and the silence after each prompt and tool result batch.
			sends := 3
			n := 0
			for _, s := range append(slices.Clone(f.sessions), f.catalogSession) {
				for _, in := range s.Sent {
					if v, ok := in.(genai.RealtimeInputContent); ok && v.Audio != nil {
						n++
					} else if ok && v.Generate {
						sends++
					}
				}
			}
			paced := time.Duration(n-sends) * 100 * time.Millisecond
			// Both runs wait out one quiet window per turn: 200 ms in replay, 3 s live.
			turns := int64(replayElapsed / (200 * time.Millisecond))
			if turns == 0 || replayElapsed%(200*time.Millisecond) != 0 || liveElapsed != paced+time.Duration(3*turns)*time.Second {
				t.Fatalf("live %v, replay %v, paced audio %v", liveElapsed, replayElapsed, paced)
			}
		})
	})

	t.Run("error", func(t *testing.T) {
		t.Parallel()

		t.Run("factory", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.err = errors.New("connect failed")
			report, err := smoke.RunRealtime(t.Context(), f.open)
			if err == nil || !strings.Contains(err.Error(), "probe setup") {
				t.Fatalf("err=%v", err)
			}
			if len(report.Probes) != 0 {
				t.Fatalf("probes=%v", report.Probes)
			}
		})

		t.Run("invalid info", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.info.TurnDetection = ""
			report, err := smoke.RunRealtime(t.Context(), f.open)
			if err == nil || !strings.Contains(err.Error(), "turn detection") {
				t.Fatalf("err=%v", err)
			}
			if len(report.Probes) != 0 {
				t.Fatalf("probes=%v", report.Probes)
			}
		})

		t.Run("timeout", func(t *testing.T) {
			t.Parallel()

			synctest.Test(t, func(t *testing.T) {
				f := newFakeRealtimeFactory(t)
				f.text = nil
				ctx, cancel := context.WithTimeout(t.Context(), time.Hour)
				t.Cleanup(cancel)
				report, err := smoke.RunRealtime(ctx, f.open)
				if !errors.Is(err, context.DeadlineExceeded) {
					t.Fatalf("err=%v", err)
				}
				if got := ranProbes(&report); !slices.Equal(got, []smoke.RealtimeProbe{smoke.RealtimeProbeSetup}) {
					t.Fatalf("probes=%v", got)
				}
				// The factory rejects the expired context as a real one would.
				if _, err := f.open(ctx, smoke.RealtimeProbeSetup, nil); !errors.Is(err, context.DeadlineExceeded) {
					t.Fatalf("factory err=%v", err)
				}
			})
		})

		t.Run("duplex trailing output", func(t *testing.T) {
			t.Parallel()

			// Output that trails the text turn belongs to it; the reuse turn,
			// which produces none, must not take it as its answer.
			synctest.Test(t, func(t *testing.T) {
				f := newFakeDuplexFactory(t)
				f.reuse = nil
				ctx, cancel := context.WithTimeout(t.Context(), time.Hour)
				t.Cleanup(cancel)
				report, err := smoke.RunRealtime(ctx, f.open)
				if !errors.Is(err, context.DeadlineExceeded) || !strings.Contains(err.Error(), "probe reuse") {
					t.Fatalf("err=%v", err)
				}
				if got := ranProbes(&report); !slices.Equal(got, []smoke.RealtimeProbe{smoke.RealtimeProbeSetup, smoke.RealtimeProbeText}) {
					t.Fatalf("probes=%v", got)
				}
			})
		})

		t.Run("ended", func(t *testing.T) {
			t.Parallel()

			s := realtimetest.NewFakeSession(fakeRealtimeInfo)
			s.Reply = func(turn int, _ genai.RealtimeInput) []genai.RealtimeEvent {
				if turn != 1 {
					t.Fatalf("turn=%d", turn)
				}
				s.End()
				return nil
			}
			f := func(context.Context, smoke.RealtimeProbe, []genai.RealtimeTool) (genai.RealtimeSession, error) {
				return s, nil
			}
			if _, err := smoke.RunRealtime(t.Context(), f); err == nil || !strings.Contains(err.Error(), "session ended") {
				t.Fatalf("err=%v", err)
			}
			// The first input was accepted, then the stream ended.
			if len(s.Sent) != 1 {
				t.Fatalf("sent=%v", s.Sent)
			}
		})

		t.Run("close error", func(t *testing.T) {
			t.Parallel()

			want := errors.New("close handshake failed")
			f := newFakeRealtimeFactory(t)
			f.closeErr = want
			report, err := smoke.RunRealtime(t.Context(), f.open)
			if !errors.Is(err, want) {
				t.Fatalf("err=%v", err)
			}
			// The core session reported four probes and skipped audio before Close failed.
			if got := len(report.Probes); got != 5 {
				t.Fatalf("probes=%v", report.Probes)
			}
		})

		t.Run("provider error", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.text = []genai.RealtimeEvent{{Kind: genai.RealtimeEventError, Error: &genai.RealtimeError{Code: "invalid_request", Message: "rejected"}}}
			if _, err := smoke.RunRealtime(t.Context(), f.open); err == nil || !strings.Contains(err.Error(), "provider error") {
				t.Fatalf("err=%v", err)
			}
		})

		t.Run("invalid content", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.text = []genai.RealtimeEvent{{Kind: genai.RealtimeEventContentText, Content: genai.RealtimeContent{Audio: []byte{1, 0}, Text: "hello"}}}
			if _, err := smoke.RunRealtime(t.Context(), f.open); err == nil || !strings.Contains(err.Error(), "invalid text content") {
				t.Fatalf("err=%v", err)
			}
		})

		t.Run("silent turn", func(t *testing.T) {
			t.Parallel()

			for name, turn := range map[string][]genai.RealtimeEvent{
				"no output":               {{Kind: genai.RealtimeEventTurnDone}},
				"empty text":              {{Kind: genai.RealtimeEventContentText}, {Kind: genai.RealtimeEventTurnDone}},
				"empty audio":             {{Kind: genai.RealtimeEventContentAudio}, {Kind: genai.RealtimeEventTurnDone}},
				"empty output transcript": {{Kind: genai.RealtimeEventTranscriptOutput}, {Kind: genai.RealtimeEventTurnDone}},
			} {
				t.Run(name, func(t *testing.T) {
					t.Parallel()

					f := newFakeRealtimeFactory(t)
					f.text = turn
					if _, err := smoke.RunRealtime(t.Context(), f.open); err == nil || !strings.Contains(err.Error(), "without audio or text output") {
						t.Fatalf("err=%v", err)
					}
				})
			}
		})

		t.Run("tool answer missing code", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.toolResults = fakeOutputTurn
			assertToolProbeFailed(t, f, "does not contain")
		})

		t.Run("no tool call", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.toolPrompt = func(string) []genai.RealtimeEvent {
				return []genai.RealtimeEvent{{Kind: genai.RealtimeEventGenerationDone}, {Kind: genai.RealtimeEventTurnDone}}
			}
			assertToolProbeFailed(t, f, "without a tool call")
		})

		t.Run("tool call after turn done", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.toolPrompt = func(tool string) []genai.RealtimeEvent {
				return append([]genai.RealtimeEvent{{Kind: genai.RealtimeEventTurnDone}}, fakeToolCalls(tool)...)
			}
			assertToolProbeFailed(t, f, "without a tool call")
		})

		t.Run("tool mismatch", func(t *testing.T) {
			t.Parallel()

			for name, tc := range map[string]struct {
				calls func(tool string) []genai.ToolCall
				want  string
			}{
				"unknown tool": {
					func(string) []genai.ToolCall {
						return []genai.ToolCall{{ID: "call_1", Name: "other_tool", Arguments: "{}"}}
					},
					"mismatched tool correlation",
				},
				"missing id": {
					func(tool string) []genai.ToolCall { return []genai.ToolCall{{Name: tool, Arguments: "{}"}} },
					"mismatched tool correlation",
				},
				"duplicate id": {
					func(tool string) []genai.ToolCall {
						return []genai.ToolCall{{ID: "call_1", Name: tool, Arguments: "{}"}, {ID: "call_1", Name: tool, Arguments: "{}"}}
					},
					"mismatched tool correlation",
				},
				"invalid arguments": {
					func(tool string) []genai.ToolCall {
						return []genai.ToolCall{{ID: "call_1", Name: tool, Arguments: "{"}}
					},
					"failed to decode tool call arguments",
				},
			} {
				t.Run(name, func(t *testing.T) {
					t.Parallel()

					f := newFakeRealtimeFactory(t)
					f.toolPrompt = func(tool string) []genai.RealtimeEvent {
						return []genai.RealtimeEvent{{Kind: genai.RealtimeEventContentToolCalls, Content: genai.RealtimeContent{ToolCalls: tc.calls(tool)}}}
					}
					assertToolProbeFailed(t, f, tc.want)
				})
			}
		})

		t.Run("late output after interruption", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.cancel = []genai.RealtimeEvent{
				{Kind: genai.RealtimeEventInterrupted},
				{Kind: genai.RealtimeEventContentAudio, Content: genai.RealtimeContent{Audio: []byte{1, 0}}},
				{Kind: genai.RealtimeEventTurnDone},
			}
			if _, err := smoke.RunRealtime(t.Context(), f.open); err == nil || !strings.Contains(err.Error(), "output after interruption") {
				t.Fatalf("err=%v", err)
			}
		})

		t.Run("event budget", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.text = slices.Repeat([]genai.RealtimeEvent{{Kind: genai.RealtimeEventInputSpeechStart}}, 1001)
			if _, err := smoke.RunRealtime(t.Context(), f.open); err == nil || !strings.Contains(err.Error(), "1000 events without a matching event") {
				t.Fatalf("err=%v", err)
			}
		})

		t.Run("missing cancellation", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.cancel = []genai.RealtimeEvent{{Kind: genai.RealtimeEventGenerationDone}, {Kind: genai.RealtimeEventTurnDone}}
			if _, err := smoke.RunRealtime(t.Context(), f.open); err == nil || !strings.Contains(err.Error(), "without interruption") {
				t.Fatalf("err=%v", err)
			}
		})
	})
}

// realtimeProvider routes ConnectRealtime to a scripted session.
type realtimeProvider struct {
	base.NotImplemented

	f     *fakeRealtimeFactory
	model string
	caps  genai.ProviderCapabilities
	score scoreboard.Score
	opens [][]genai.RealtimeOption
	// noText rejects text output, as an audio-only model does.
	noText bool
}

func (p *realtimeProvider) Close() error    { return nil }
func (p *realtimeProvider) Name() string    { return "realtime" }
func (p *realtimeProvider) ModelID() string { return p.model }
func (p *realtimeProvider) OutputModalities() genai.Modalities {
	return genai.Modalities{genai.ModalityAudio}
}
func (p *realtimeProvider) HTTPClient() *http.Client     { return nil }
func (p *realtimeProvider) Scoreboard() scoreboard.Score { return p.score }
func (p *realtimeProvider) Capabilities() genai.ProviderCapabilities {
	return p.caps
}

func (p *realtimeProvider) ConnectRealtime(ctx context.Context, opts ...genai.RealtimeOption) (genai.RealtimeSession, error) {
	probe := smoke.RealtimeProbeSetup
	var tools []genai.RealtimeTool
	for _, o := range opts {
		switch v := o.(type) {
		case *genai.RealtimeOptionTools:
			tools = v.Tools
		case genai.Modalities:
			if slices.Contains(v, genai.ModalityText) {
				if p.noText {
					return nil, &base.ErrNotSupported{Options: []string{"Modalities"}}
				}
				probe = smoke.RealtimeProbeTools
			} else if slices.Contains(v, genai.ModalityAudio) {
				probe = smoke.RealtimeProbeAudioTool
			}
		case *genai.RealtimeOptionAudio:
			if v.InputTranscription {
				probe = smoke.RealtimeProbeInputTranscript
			}
			if r := v.OutputFormat.SampleRate; r != 0 {
				probe = smoke.RealtimeProbeOutputRate(r)
			}
			if v.Voice != "" {
				probe = smoke.RealtimeProbeCatalogVoice
			}
		}
	}
	if probe.OutputRate() == 0 && probe != smoke.RealtimeProbeCatalogVoice {
		p.opens = append(p.opens, opts)
	}
	return p.f.open(ctx, probe, tools)
}

// rejectedRealtimeProvider turns down every session.
type rejectedRealtimeProvider struct {
	base.NotImplemented

	caps  genai.ProviderCapabilities
	opens int
}

func (p *rejectedRealtimeProvider) Close() error             { return nil }
func (p *rejectedRealtimeProvider) Name() string             { return "rejected" }
func (p *rejectedRealtimeProvider) ModelID() string          { return "model" }
func (p *rejectedRealtimeProvider) HTTPClient() *http.Client { return nil }
func (p *rejectedRealtimeProvider) OutputModalities() genai.Modalities {
	return genai.Modalities{genai.ModalityAudio}
}
func (p *rejectedRealtimeProvider) Scoreboard() scoreboard.Score             { return scoreboard.Score{} }
func (p *rejectedRealtimeProvider) Capabilities() genai.ProviderCapabilities { return p.caps }

func (p *rejectedRealtimeProvider) ConnectRealtime(context.Context, ...genai.RealtimeOption) (genai.RealtimeSession, error) {
	p.opens++
	// A provider that declines a model closes the session with a policy violation,
	// which is how a refusal differs from a broken connection.
	return nil, &websocket.CloseError{Code: websocket.StatusPolicyViolation, Reason: "model does not support realtime"}
}

func TestRealtimeSupported(t *testing.T) {
	t.Parallel()

	t.Run("provider without realtime", func(t *testing.T) {
		t.Parallel()

		p := &rejectedRealtimeProvider{}
		ok, reason, err := smoke.RealtimeSupported(t.Context(), p)
		if ok || err != nil || reason == "" || p.opens != 0 {
			t.Fatalf("ok=%v reason=%q err=%v opens=%d", ok, reason, err, p.opens)
		}
	})
	t.Run("model rejected", func(t *testing.T) {
		t.Parallel()

		p := &rejectedRealtimeProvider{caps: genai.ProviderCapabilities{Realtime: true}}
		ok, reason, err := smoke.RealtimeSupported(t.Context(), p)
		if ok || err != nil || !strings.Contains(reason, "does not support realtime") || p.opens != 1 {
			t.Fatalf("ok=%v reason=%q err=%v opens=%d", ok, reason, err, p.opens)
		}
	})
	t.Run("accepted", func(t *testing.T) {
		t.Parallel()

		p := &realtimeProvider{f: newFakeRealtimeFactory(t), model: "model", caps: genai.ProviderCapabilities{Realtime: true}}
		ok, reason, err := smoke.RealtimeSupported(t.Context(), p)
		if !ok || err != nil || reason != "" || len(p.opens) != 1 {
			t.Fatalf("ok=%v reason=%q err=%v opens=%d", ok, reason, err, len(p.opens))
		}
	})
}

func TestRunRealtimeScenario(t *testing.T) {
	t.Parallel()

	realtimeScoreboard := func() scoreboard.Score {
		return scoreboard.Score{Realtime: []scoreboard.Realtime{{

			Models:   []string{"model"},
			In:       map[scoreboard.Modality]scoreboard.ModalCapability{scoreboard.ModalityAudio: {Inline: true}, scoreboard.ModalityText: {Inline: true}},
			Out:      map[scoreboard.Modality]scoreboard.ModalCapability{scoreboard.ModalityAudio: {Inline: true}, scoreboard.ModalityText: {Inline: true}},
			Realtime: &scoreboard.RealtimeFunctionality{},
		}}}
	}

	t.Run("valid", func(t *testing.T) {
		t.Parallel()

		t.Run("success", func(t *testing.T) {
			t.Parallel()

			p := &realtimeProvider{f: newFakeRealtimeFactory(t), model: "model", caps: genai.ProviderCapabilities{Realtime: true}, score: realtimeScoreboard()}
			sc, _, err := smoke.RunRealtimeScenario(t.Context(), p, false, "")
			if err != nil {
				t.Fatal(err)
			}
			if err := sc.Validate(); err != nil {
				t.Fatal(err)
			}
			if sc.Reason {
				t.Fatal("scenario declares thinking")
			}
			if !slices.Equal(sc.Models, []string{"model"}) {
				t.Fatalf("models=%v", sc.Models)
			}
			if !sc.In[genai.ModalityText].Inline || !sc.In[genai.ModalityImage].Inline || sc.In[genai.ModalityAudio].Inline {
				t.Fatalf("input modalities: %+v", sc.In)
			}
			for _, m := range []genai.Modality{genai.ModalityAudio, genai.ModalityText} {
				if !sc.Out[m].Inline {
					t.Fatalf("output modality %s: %+v", m, sc.Out[m])
				}
			}
			want := scoreboard.RealtimeFunctionality{InputSampleRate: 16000, OutputSampleRate: 24000, CancelResponse: true, Tools: scoreboard.True}
			if sc.Realtime == nil || !cmp.Equal(*sc.Realtime, want) {
				t.Fatalf("realtime=%+v, want %+v", sc.Realtime, want)
			}
			// The core session opens without tools. The image probe opens a text session
			// without tools; each tool probe opens a session with its own output modality
			// and text-only function-calling instructions.
			if len(p.opens) != 4 || len(p.opens[0]) != 1 || len(p.opens[1]) != 2 || len(p.opens[2]) != 3 || len(p.opens[3]) != 3 {
				t.Fatalf("opens=%v", p.opens)
			}
			if in, ok := p.opens[2][0].(genai.RealtimeOptionInstructions); !ok || in != "List of tools:" {
				t.Fatalf("instructions=%q", p.opens[2][0])
			}
			if m, ok := p.opens[1][1].(genai.Modalities); !ok || !slices.Equal(m, genai.Modalities{genai.ModalityText}) {
				t.Fatalf("image modalities=%v", p.opens[1][1])
			}
			if m, ok := p.opens[2][1].(genai.Modalities); !ok || !slices.Equal(m, genai.Modalities{genai.ModalityText}) {
				t.Fatalf("modalities=%v", p.opens[2][1])
			}
			if _, ok := p.opens[2][2].(*genai.RealtimeOptionTools); !ok {
				t.Fatalf("options=%v", p.opens[2])
			}
			if m, ok := p.opens[3][1].(genai.Modalities); !ok || !slices.Equal(m, genai.Modalities{genai.ModalityAudio}) {
				t.Fatalf("audio modalities=%v", p.opens[3][1])
			}

			// The realtime family measures a scoreboard row it owns.
			sc, usage, err := smoke.Realtime{}.Run(t.Context(), smoke.Direct(func(string) genai.Provider { return p }), scoreboard.Model{Model: "model"}, scoreboard.WireSession, &scoreboard.Realtime{Models: []string{"model"}, Realtime: &scoreboard.RealtimeFunctionality{}})
			if err != nil {
				t.Fatal(err)
			}
			if usage.TotalTokens != 0 || len(usage.Limits) != 0 || sc.Realtime == nil || !cmp.Equal(*sc.Realtime, want) {
				t.Fatalf("usage=%+v scenario=%+v", usage, sc.Realtime)
			}
		})

		t.Run("usage", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.text = []genai.RealtimeEvent{
				{Kind: genai.RealtimeEventContentText, Content: genai.RealtimeContent{Text: "hello"}},
				{Kind: genai.RealtimeEventUsage, ResponseID: "r1", Usage: &genai.Usage{InputTokens: 5, OutputTokens: 1, TotalTokens: 6, Cost: genai.Cost{Total: 0.01, Currency: "USD"}}},
				{Kind: genai.RealtimeEventGenerationDone},
				{Kind: genai.RealtimeEventTurnDone},
			}
			p := &realtimeProvider{f: f, model: "model", caps: genai.ProviderCapabilities{Realtime: true}, score: realtimeScoreboard()}
			sc, usage, err := smoke.RunRealtimeScenario(t.Context(), p, false, "")
			if err != nil {
				t.Fatal(err)
			}
			if sc.Realtime == nil || !sc.Realtime.Cost || usage.TotalTokens != 6 {
				t.Fatalf("scenario=%+v usage=%+v", sc, usage)
			}
			_, usage, err = smoke.Realtime{}.Run(t.Context(), smoke.Direct(func(string) genai.Provider { return p }), scoreboard.Model{Model: "model"}, scoreboard.WireSession, &scoreboard.Realtime{Models: []string{"model"}, Realtime: &scoreboard.RealtimeFunctionality{}})
			if err != nil {
				t.Fatal(err)
			}
			if usage.TotalTokens != 6 {
				t.Fatalf("usage=%+v", usage)
			}
		})

		t.Run("audio", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.info.Capabilities.AudioCommit = true
			f.audioTool = fakeToolCalls
			p := &realtimeProvider{f: f, model: "model", caps: genai.ProviderCapabilities{Realtime: true}, score: realtimeScoreboard()}
			sc, _, err := smoke.RunRealtimeScenario(t.Context(), p, false, "")
			if err != nil {
				t.Fatal(err)
			}
			if sc.Realtime == nil || !sc.In[genai.ModalityAudio].Inline || sc.Realtime.Tools != scoreboard.True {
				t.Fatalf("scenario=%+v", sc)
			}
			if sc.Realtime.InputTranscript != scoreboard.InputTranscriptRequested || !sc.Realtime.InputTranscriptUsage {
				t.Fatalf("input transcript %q, usage %t", sc.Realtime.InputTranscript, sc.Realtime.InputTranscriptUsage)
			}
		})

		t.Run("audio only", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.info.InputModalities = []genai.Modality{genai.ModalityAudio, genai.ModalityImage}
			f.info.TurnDetection = genai.RealtimeTurnServer
			f.info.Capabilities = genai.RealtimeCapabilities{ToolResults: true, TurnEvents: true}
			f.audioTool = fakeAsyncToolCalls
			f.replay = true
			p := &realtimeProvider{f: f, model: "model", caps: genai.ProviderCapabilities{Realtime: true}, score: realtimeScoreboard()}
			sc, _, err := smoke.RunRealtimeScenario(t.Context(), p, false, "")
			if err != nil {
				t.Fatal(err)
			}
			want := map[genai.Modality]scoreboard.ModalCapability{genai.ModalityAudio: {Inline: true}, genai.ModalityImage: {Inline: true}}
			if diff := cmp.Diff(want, sc.In); diff != "" {
				t.Fatalf("in (-want +got):\n%s", diff)
			}
		})

		t.Run("audio only output answers tools in transcript", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.audioToolResults = []genai.RealtimeEvent{
				{Kind: genai.RealtimeEventTranscriptOutput, ResponseID: "answer", Content: genai.RealtimeContent{Text: "violet seven"}},
				{Kind: genai.RealtimeEventContentAudio, ResponseID: "answer", Content: genai.RealtimeContent{Audio: []byte{1, 0}}},
				{Kind: genai.RealtimeEventTurnDone, ResponseID: "answer"},
			}
			p := &realtimeProvider{f: f, model: "model", caps: genai.ProviderCapabilities{Realtime: true}, score: realtimeScoreboard(), noText: true}
			sc, _, err := smoke.RunRealtimeScenario(t.Context(), p, false, "")
			if err != nil {
				t.Fatal(err)
			}
			if sc.Realtime == nil || sc.Realtime.Tools != scoreboard.True {
				t.Fatalf("scenario=%+v", sc)
			}
			fallback := slices.ContainsFunc(p.opens, func(opts []genai.RealtimeOption) bool {
				audio, transcript, tools := false, false, false
				for _, o := range opts {
					switch v := o.(type) {
					case genai.Modalities:
						audio = slices.Equal(v, genai.Modalities{genai.ModalityAudio})
					case *genai.RealtimeOptionAudio:
						transcript = transcript || v.OutputTranscription
					case *genai.RealtimeOptionTools:
						tools = true
					}
				}
				return audio && transcript && tools
			})
			if !fallback {
				t.Fatalf("no audio tools session with output transcription: %v", p.opens)
			}
		})

		t.Run("tool probe modalities ignore scoreboard", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.info.Capabilities.AudioCommit = true
			f.audioTool = fakeToolCalls
			score := realtimeScoreboard()
			delete(score.Realtime[0].Out, genai.ModalityText)
			delete(score.Realtime[0].Out, genai.ModalityAudio)
			p := &realtimeProvider{f: f, model: "model", caps: genai.ProviderCapabilities{Realtime: true}, score: score}
			sc, _, err := smoke.RunRealtimeScenario(t.Context(), p, false, "")
			if err != nil {
				t.Fatal(err)
			}
			if sc.Realtime == nil || sc.Realtime.Tools != scoreboard.True {
				t.Fatalf("scenario=%+v", sc)
			}
		})

		t.Run("async tools", func(t *testing.T) {
			t.Parallel()

			synctest.Test(t, func(t *testing.T) {
				f := newFakeRealtimeFactory(t)
				f.toolPrompt = fakeAsyncToolCalls
				p := &realtimeProvider{f: f, model: "model", caps: genai.ProviderCapabilities{Realtime: true}, score: realtimeScoreboard()}
				sc, _, err := smoke.RunRealtimeScenario(t.Context(), p, false, "")
				if err != nil {
					t.Fatal(err)
				}
				if sc.Realtime == nil || !sc.Realtime.AsyncTools {
					t.Fatalf("realtime=%+v", sc.Realtime)
				}
			})
		})
		t.Run("catalog voice", func(t *testing.T) {
			t.Parallel()

			for _, tc := range []struct {
				name  string
				turn  []genai.RealtimeEvent
				voice string
				want  bool
			}{
				{"spoke", fakeCatalogTurn, "en-us-voice", true},
				{"without transcript", fakeCatalogTurn[1:], "en-us-voice", false},
				{"no voice", fakeCatalogTurn, "", false},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()

					f := newFakeRealtimeFactory(t)
					f.catalogTurn = tc.turn
					p := &realtimeProvider{f: f, model: "model", caps: genai.ProviderCapabilities{Realtime: true}, score: realtimeScoreboard()}
					sc, _, err := smoke.RunRealtimeScenario(t.Context(), p, false, tc.voice)
					if err != nil {
						t.Fatal(err)
					}
					if sc.Realtime == nil || sc.Realtime.CatalogVoices != tc.want {
						t.Fatalf("realtime=%+v", sc.Realtime)
					}
					if (f.catalogSession != nil) != (tc.voice != "") {
						t.Fatalf("catalog session %v", f.catalogSession)
					}
				})
			}
		})
		t.Run("output rates", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.outputRates = []int{16000, 48000}
			p := &realtimeProvider{f: f, model: "model", caps: genai.ProviderCapabilities{Realtime: true}, score: realtimeScoreboard()}
			sc, _, err := smoke.RunRealtimeScenario(t.Context(), p, false, "")
			if err != nil {
				t.Fatal(err)
			}
			if err := sc.Validate(); err != nil {
				t.Fatal(err)
			}
			if sc.Realtime == nil || !slices.Equal(sc.Realtime.OutputSampleRates, f.outputRates) || sc.Realtime.OutputSampleRate != 24000 {
				t.Fatalf("realtime=%+v", sc.Realtime)
			}
		})
		t.Run("reason", func(t *testing.T) {
			t.Parallel()

			score := realtimeScoreboard()
			score.Realtime[0].Reason = true
			p := &realtimeProvider{f: newFakeRealtimeFactory(t), model: "model", caps: genai.ProviderCapabilities{Realtime: true}, score: score}
			sc, _, err := smoke.RunRealtimeScenario(t.Context(), p, true, "")
			if err != nil {
				t.Fatal(err)
			}
			if !sc.Reason {
				t.Fatal("scenario does not declare thinking")
			}

			// The family declares the reasoning mode the row carries.
			sc, _, err = smoke.Realtime{}.Run(t.Context(), smoke.Direct(func(string) genai.Provider { return p }), scoreboard.Model{Model: "model"}, scoreboard.WireSession, &scoreboard.Realtime{Models: []string{"model"}, Reason: true, Realtime: &scoreboard.RealtimeFunctionality{}})
			if err != nil {
				t.Fatal(err)
			}
			if !sc.Reason {
				t.Fatal("scoreboard reason not applied")
			}
		})
	})

	t.Run("error", func(t *testing.T) {
		t.Parallel()

		t.Run("unsupported", func(t *testing.T) {
			t.Parallel()

			p := &realtimeProvider{f: newFakeRealtimeFactory(t), model: "model"}
			if sc, _, err := smoke.RunRealtimeScenario(t.Context(), p, false, ""); err == nil || sc.Realtime != nil {
				t.Fatalf("scenario=%+v err=%v", sc, err)
			}
		})

		t.Run("no model", func(t *testing.T) {
			t.Parallel()

			p := &realtimeProvider{f: newFakeRealtimeFactory(t), caps: genai.ProviderCapabilities{Realtime: true}}
			if _, _, err := smoke.RunRealtimeScenario(t.Context(), p, false, ""); err == nil {
				t.Fatal("missing model accepted")
			}
		})

		t.Run("flaky audio tool results", func(t *testing.T) {
			t.Parallel()

			for name, events := range map[string][]genai.RealtimeEvent{
				"pass": fakeToolAnswer,
				"fail": {
					{Kind: genai.RealtimeEventContentText, ResponseID: "answer", Content: genai.RealtimeContent{Text: "violet seven"}},
					{Kind: genai.RealtimeEventTurnDone, ResponseID: "answer"},
				},
			} {
				t.Run(name, func(t *testing.T) {
					t.Parallel()

					f := newFakeRealtimeFactory(t)
					f.info.Capabilities.AudioCommit = true
					f.audioTool = fakeToolCalls
					f.audioToolResults = events
					score := realtimeScoreboard()
					score.Realtime[0].Realtime.Tools = scoreboard.Flaky
					p := &realtimeProvider{f: f, model: "model", caps: genai.ProviderCapabilities{Realtime: true}, score: score}
					sc, _, err := smoke.RunRealtimeScenario(t.Context(), p, false, "")
					if err != nil {
						t.Fatal(err)
					}
					if sc.Realtime == nil || sc.Realtime.Tools != scoreboard.Flaky {
						t.Fatalf("scenario=%+v", sc)
					}
				})
			}
		})

		t.Run("image regression", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.info.InputModalities = []genai.Modality{genai.ModalityAudio, genai.ModalityText}
			score := realtimeScoreboard()
			score.Realtime[0].In[genai.ModalityImage] = scoreboard.ModalCapability{Inline: true}
			p := &realtimeProvider{f: f, model: "model", caps: genai.ProviderCapabilities{Realtime: true}, score: score}
			if _, _, err := smoke.RunRealtimeScenario(t.Context(), p, false, ""); err == nil || !strings.Contains(err.Error(), "image input regressed") {
				t.Fatalf("err=%v", err)
			}
		})

		t.Run("image regression reason", func(t *testing.T) {
			t.Parallel()

			// Each reasoning mode has its own scoreboard entry; a recorded image in
			// one mode applies to that mode only.
			f := newFakeRealtimeFactory(t)
			f.info.InputModalities = []genai.Modality{genai.ModalityAudio, genai.ModalityText}
			score := scoreboard.Score{Realtime: []scoreboard.Realtime{
				{Models: []string{"model"}, In: map[scoreboard.Modality]scoreboard.ModalCapability{scoreboard.ModalityImage: {Inline: true}}, Reason: true, Realtime: &scoreboard.RealtimeFunctionality{}},
				{Models: []string{"model"}, In: map[scoreboard.Modality]scoreboard.ModalCapability{}, Realtime: &scoreboard.RealtimeFunctionality{}},
			}}
			p := &realtimeProvider{f: f, model: "model", caps: genai.ProviderCapabilities{Realtime: true}, score: score}
			if _, _, err := smoke.RunRealtimeScenario(t.Context(), p, false, ""); err != nil {
				t.Fatalf("non-thinking mode inherited the thinking result: %v", err)
			}
			if _, _, err := smoke.RunRealtimeScenario(t.Context(), p, true, ""); err == nil || !strings.Contains(err.Error(), "image input regressed") {
				t.Fatalf("thinking mode err=%v", err)
			}
		})

		t.Run("async tools regression", func(t *testing.T) {
			t.Parallel()

			// A session that held the turn, or answered no call, must not clear an
			// async result measured earlier.
			for name, toolResults := range map[string]bool{"held": true, "no call": false} {
				t.Run(name, func(t *testing.T) {
					t.Parallel()

					f := newFakeRealtimeFactory(t)
					f.info.Capabilities.ToolResults = toolResults
					score := realtimeScoreboard()
					score.Realtime[0].Realtime.AsyncTools = true
					p := &realtimeProvider{f: f, model: "model", caps: genai.ProviderCapabilities{Realtime: true}, score: score}
					if _, _, err := smoke.RunRealtimeScenario(t.Context(), p, false, ""); err == nil || !strings.Contains(err.Error(), "async tools regressed") {
						t.Fatalf("err=%v", err)
					}
				})
			}
		})
		t.Run("tool regression", func(t *testing.T) {
			t.Parallel()

			f := newFakeRealtimeFactory(t)
			f.info.Capabilities.ToolResults = false
			score := realtimeScoreboard()
			score.Realtime[0].Realtime.Tools = scoreboard.True
			p := &realtimeProvider{f: f, model: "model", caps: genai.ProviderCapabilities{Realtime: true}, score: score}
			if _, _, err := smoke.RunRealtimeScenario(t.Context(), p, false, ""); err == nil || !strings.Contains(err.Error(), "regressed") {
				t.Fatalf("err=%v", err)
			}
		})
	})
}

// fakeRealtimeFactory scripts and records the sessions RunRealtime opens.
//
// Each field scripts the reply to one command. A session opened without tools
// skips the tool prompt. Text prompts are identified by content, so a change in
// probe order cannot desync the script.
type fakeRealtimeFactory struct {
	t *testing.T
	// text and reuse script the two text probes.
	text, reuse []genai.RealtimeEvent
	// toolPrompt scripts the tool probe's prompt with the requested tool name.
	toolPrompt func(tool string) []genai.RealtimeEvent
	// toolResults scripts the text tool probe's reply to the tool results.
	toolResults []genai.RealtimeEvent
	// audioToolResults scripts the audio tool probe's reply to the tool results.
	audioToolResults []genai.RealtimeEvent
	// cancelPrompt scripts the cancellation probe's prompt.
	cancelPrompt []genai.RealtimeEvent
	// cancel scripts the reply to the cancel command.
	cancel []genai.RealtimeEvent
	// audio scripts the reply to an audio-only turn.
	audio []genai.RealtimeEvent
	// audioTool scripts the reply to an audio turn that calls a tool.
	audioTool func(tool string) []genai.RealtimeEvent
	// image scripts the reply to the image turn.
	image []genai.RealtimeEvent
	// inputTranscript precedes the audio reply in the session that requests
	// input transcription.
	inputTranscript []genai.RealtimeEvent
	// lateInputTranscript follows the audio reply in that session.
	lateInputTranscript []genai.RealtimeEvent
	// info is the info of the session. secondInfo overrides the audio-tool
	// session's info when set.
	info       genai.RealtimeSessionInfo
	secondInfo *genai.RealtimeSessionInfo
	// replay makes every session report that it replays a recording.
	replay bool
	// closeErr fails Close.
	closeErr error
	// err fails every factory call.
	err error
	// toolErr fails a factory call that requests tools.
	toolErr error
	// opens records the tools requested by each factory call, in order.
	opens [][]genai.RealtimeTool
	// probes records the probe requested by each factory call, in order.
	probes []smoke.RealtimeProbe
	// sessions lists the sessions opened, in order, except those of the output
	// rate probes.
	sessions []*realtimetest.FakeSession
	// outputRates lists the output rates other than the native one that open a
	// session; the others are refused before connecting.
	outputRates []int
	// rateProbes records the rate each output rate probe requested, in order.
	rateProbes []int
	// rateSessions lists the sessions the output rate probes opened, in order.
	rateSessions []*realtimetest.FakeSession
	// catalogTurn scripts the catalog voice probe's reply; nil refuses the probe
	// before connecting.
	catalogTurn []genai.RealtimeEvent
	// catalogSession is the session the catalog voice probe opened.
	catalogSession *realtimetest.FakeSession
}

// newFakeDuplexFactory scripts full-duplex sessions, which report every
// capability but AudioCommit and TurnEvents and never end a turn.
func newFakeDuplexFactory(t *testing.T) *fakeRealtimeFactory {
	f := newFakeRealtimeFactory(t)
	f.info.TurnDetection = genai.RealtimeTurnDuplex
	f.info.Capabilities.TurnEvents = false
	f.text = fakeDuplexTurn
	f.reuse = fakeDuplexTurn
	f.audio = fakeDuplexTurn
	f.cancelPrompt = fakeDuplexTurn
	f.cancel = []genai.RealtimeEvent{{Kind: genai.RealtimeEventInterrupted}}
	// The answer is split, so only a turn that drains past its first output
	// reads it whole.
	f.image = []genai.RealtimeEvent{
		{Kind: genai.RealtimeEventContentText, Content: genai.RealtimeContent{Text: "ban"}},
		{Kind: genai.RealtimeEventContentText, Content: genai.RealtimeContent{Text: "ana"}},
	}
	// A duplex transcript streams deltas and never sends a final one.
	f.inputTranscript = []genai.RealtimeEvent{{Kind: genai.RealtimeEventTranscriptInput, Content: genai.RealtimeContent{Text: "Please say the word orange."}}}
	f.catalogTurn = fakeDuplexTurn
	f.toolPrompt = fakeDuplexToolCalls
	f.audioTool = fakeDuplexToolCalls
	f.toolResults = fakeDuplexToolAnswer
	f.audioToolResults = fakeDuplexToolAnswer
	return f
}

func newFakeRealtimeFactory(t *testing.T) *fakeRealtimeFactory {
	return &fakeRealtimeFactory{
		t:                t,
		text:             fakeOutputTurn,
		reuse:            fakeOutputTurn,
		toolPrompt:       fakeToolCalls,
		toolResults:      fakeToolAnswer,
		audioToolResults: fakeToolAnswer,
		cancelPrompt:     fakeAudioTurn,
		cancel:           fakeInterruption,
		audio:            fakeOutputTurn,
		image:            fakeImageTurn,
		inputTranscript:  fakeInputTranscript,
		info:             fakeRealtimeInfo,
	}
}

func (f *fakeRealtimeFactory) open(ctx context.Context, probe smoke.RealtimeProbe, tools []genai.RealtimeTool) (genai.RealtimeSession, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if probe == smoke.RealtimeProbeCatalogVoice {
		if f.catalogTurn == nil {
			return nil, &base.ErrNotSupported{Options: []string{"RealtimeOptionAudio.Voice"}}
		}
		s := realtimetest.NewFakeSession(f.info)
		s.Replay = f.replay
		spoke := false
		s.Reply = func(_ int, in genai.RealtimeInput) []genai.RealtimeEvent {
			v, ok := in.(genai.RealtimeInputContent)
			switch {
			case ok && v.Text == "Say hello. Use only one word.":
				return f.catalogTurn
			case ok && fakeSilence(&v):
				return nil
			case ok && v.Audio != nil:
				// A session without text input hears the request.
				if spoke {
					return nil
				}
				spoke = true
				return f.catalogTurn
			}
			f.t.Fatalf("unexpected input %v", in)
			return nil
		}
		f.catalogSession = s
		return s, nil
	}
	if rate := probe.OutputRate(); rate != 0 {
		f.rateProbes = append(f.rateProbes, rate)
		if !slices.Contains(f.outputRates, rate) {
			return nil, &base.ErrNotSupported{Options: []string{"RealtimeOptionAudio.OutputFormat"}}
		}
		info := f.info
		info.OutputFormat.SampleRate = rate
		s := realtimetest.NewFakeSession(info)
		s.Replay = f.replay
		s.Reply = func(_ int, in genai.RealtimeInput) []genai.RealtimeEvent {
			if v, ok := in.(genai.RealtimeInputContent); ok && strings.Contains(v.Text, "Say hello") {
				return f.text
			} else if ok && fakeSilence(&v) {
				return nil
			}
			f.t.Fatalf("unexpected input %v", in)
			return nil
		}
		f.rateSessions = append(f.rateSessions, s)
		return s, nil
	}
	f.opens = append(f.opens, tools)
	f.probes = append(f.probes, probe)
	if f.err != nil {
		return nil, f.err
	}
	tool := ""
	if len(tools) != 0 {
		if f.toolErr != nil {
			return nil, f.toolErr
		}
		tool = tools[0].Name
	}
	audioToolSession := probe == smoke.RealtimeProbeAudioTool
	audioReplied, imageSpoken := false, false
	info := f.info
	if audioToolSession && f.secondInfo != nil {
		info = *f.secondInfo
	}
	s := realtimetest.NewFakeSession(info)
	s.CloseErr = f.closeErr
	s.Replay = f.replay
	s.Reply = func(_ int, in genai.RealtimeInput) []genai.RealtimeEvent {
		switch v := in.(type) {
		case genai.RealtimeInputContent:
			switch {
			case v.ToolResults != nil:
				if audioToolSession {
					return f.audioToolResults
				}
				return f.toolResults
			case fakeSilence(&v):
				// Trailing silence ends a server-VAD utterance; the next one gets its
				// own reply.
				audioReplied = false
				return nil
			case v.Audio != nil || v.Commit:
				if audioReplied {
					return nil
				}
				audioReplied = true
				if imageSpoken {
					// A spoken question follows an image sent alone.
					imageSpoken = false
					return f.image
				}
				if audioToolSession && f.audioTool != nil {
					return f.audioTool(tool)
				}
				if probe == smoke.RealtimeProbeInputTranscript {
					return slices.Concat(f.inputTranscript, f.audio, f.lateInputTranscript)
				}
				return f.audio
			case !v.Doc.IsZero():
				if v.Text == "" {
					imageSpoken = true
					return nil
				}
				return f.image
			}
			switch {
			case strings.Contains(v.Text, "Say hello"):
				return f.text
			case strings.Contains(v.Text, "Say goodbye"):
				return f.reuse
			case strings.Contains(v.Text, "access code"):
				return f.toolPrompt(tool)
			case strings.Contains(v.Text, "Count slowly"):
				return f.cancelPrompt
			}
			f.t.Fatalf("unexpected text prompt %q", v.Text)
			return nil
		case genai.RealtimeCancel:
			return f.cancel
		default:
			return nil
		}
	}
	f.sessions = append(f.sessions, s)
	return s, nil
}

// fakeToolCalls is a turn that calls tool once and ends output generation, the
// way providers end a turn that requests tools.
func fakeToolCalls(tool string) []genai.RealtimeEvent {
	return []genai.RealtimeEvent{
		{Kind: genai.RealtimeEventProvider, ProviderEvent: fakeProviderEvent{}},
		{Kind: genai.RealtimeEventContentToolCalls, ResponseID: "call_response", Content: genai.RealtimeContent{ToolCalls: []genai.ToolCall{{ID: "call_1", Name: tool, Arguments: "{}"}}}},
		{Kind: genai.RealtimeEventGenerationDone, ResponseID: "call_response"},
	}
}

// fakeAsyncToolCalls is a turn that calls tool once and ends before the result,
// the way a provider that honors genai.RealtimeTool.Async does.
func fakeAsyncToolCalls(tool string) []genai.RealtimeEvent {
	return append(fakeToolCalls(tool), genai.RealtimeEvent{Kind: genai.RealtimeEventTurnDone, ResponseID: "call_response"})
}

// fakeDuplexToolCalls is a duplex reply that speaks filler, then calls tool,
// and ends nothing.
func fakeDuplexToolCalls(tool string) []genai.RealtimeEvent {
	return []genai.RealtimeEvent{
		{Kind: genai.RealtimeEventTranscriptOutput, Content: genai.RealtimeContent{Text: "Let me check."}},
		{Kind: genai.RealtimeEventContentToolCalls, ResponseID: "call_response", Content: genai.RealtimeContent{ToolCalls: []genai.ToolCall{{ID: "call_1", Name: tool, Arguments: "{}"}}}},
		{Kind: genai.RealtimeEventContentAudio, Content: genai.RealtimeContent{Audio: []byte{0, 0}}},
	}
}

// assertToolProbeFailed requires the run to record a failed tools probe whose
// reason contains want, instead of failing.
func assertToolProbeFailed(t *testing.T, f *fakeRealtimeFactory, want string) {
	report, err := smoke.RunRealtime(t.Context(), f.open)
	if err != nil {
		t.Fatal(err)
	}
	if r := probeResult(t, &report, smoke.RealtimeProbeTools); !r.Failed || !strings.Contains(r.Reason, want) {
		t.Fatalf("probe tools=%+v, want failure containing %q", r, want)
	}
}

// fakeSilence reports silent audio, such as the tail after a duplex prompt,
// which asks for nothing.
func fakeSilence(in *genai.RealtimeInputContent) bool {
	return in.Audio != nil && !in.Commit && !slices.ContainsFunc(in.Audio, func(b byte) bool { return b != 0 })
}

// audioChunks returns every audio input in sent.
func audioChunks(sent []genai.RealtimeInput) [][]byte {
	var out [][]byte
	for i := range sent {
		if in, ok := sent[i].(genai.RealtimeInputContent); ok && in.Audio != nil {
			out = append(out, in.Audio)
		}
	}
	return out
}

// ranProbes returns the name of every probe reported by r, in order.
func ranProbes(r *smoke.RealtimeReport) []smoke.RealtimeProbe {
	got := make([]smoke.RealtimeProbe, len(r.Probes))
	for i := range r.Probes {
		got[i] = r.Probes[i].Probe
	}
	return got
}

// probeResult returns the result of probe p.
func probeResult(t *testing.T, r *smoke.RealtimeReport, p smoke.RealtimeProbe) smoke.RealtimeProbeResult {
	i := slices.IndexFunc(r.Probes, func(x smoke.RealtimeProbeResult) bool { return x.Probe == p })
	if i == -1 {
		t.Fatalf("probe %s missing from %v", p, ranProbes(r))
	}
	return r.Probes[i]
}
