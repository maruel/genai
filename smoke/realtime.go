// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Core realtime session probes, gated on reported capabilities.

package smoke

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"iter"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/realtime"
	"github.com/maruel/genai/scoreboard"
)

// RealtimeSessionFactory opens the realtime session [RunRealtime] qualifies.
//
// The factory owns model selection, credentials, instructions and provider
// options. probe identifies the probe that will use the session. tools lists the
// session tools the probe needs; an empty list opens a session without tools.
// The runner opens the core session with no tools, then opens separate sessions
// with tools for the tool probes and a separate session for the image probe.
// The factory must select the output modality the probe needs: for
// [RealtimeProbeTools] and [RealtimeProbeImage], text output when the model
// supports it or audio output with output transcription otherwise. The
// audio-tool probe needs audio output.
type RealtimeSessionFactory func(ctx context.Context, probe RealtimeProbe, tools []genai.RealtimeTool) (genai.RealtimeSession, error)

// RealtimeProbe identifies one core realtime probe.
type RealtimeProbe string

// Core realtime probes, in execution order.
const (
	RealtimeProbeSetup        RealtimeProbe = "setup"
	RealtimeProbeText         RealtimeProbe = "text"
	RealtimeProbeReuse        RealtimeProbe = "reuse"
	RealtimeProbeCancellation RealtimeProbe = "cancellation"
	RealtimeProbeAudio        RealtimeProbe = "audio"
	RealtimeProbeImage        RealtimeProbe = "image"
	RealtimeProbeAudioTool    RealtimeProbe = "audio_tool"
	RealtimeProbeTools        RealtimeProbe = "tools"
	// RealtimeProbeInputTranscript requests input transcription and speaks one
	// audio turn. It runs only when no other session sent an input transcript
	// unrequested.
	RealtimeProbeInputTranscript RealtimeProbe = "input_transcript"
	// RealtimeProbeCatalogVoice names a voice from the provider's voice-listing
	// catalog that the session does not document and asks for a one-word spoken
	// reply with an output transcript. It runs last; a factory without such a
	// voice refuses it with [base.ErrNotSupported].
	RealtimeProbeCatalogVoice RealtimeProbe = "catalog_voice"
)

// OutputRate returns the rate a [RealtimeProbeOutputRate] probe requests, or 0
// for any other probe.
func (p RealtimeProbe) OutputRate() int {
	v, ok := strings.CutPrefix(string(p), realtimeOutputRatePrefix)
	if !ok {
		return 0
	}
	rate, err := strconv.Atoi(v)
	if err != nil || rate <= 0 {
		return 0
	}
	return rate
}

// realtimeOutputRatePrefix names the probes of [RealtimeProbeOutputRate].
const realtimeOutputRatePrefix = "output_rate_"

// RealtimeOutputRates lists the PCM16 output rates the output rate probes try,
// except the session's native rate.
var RealtimeOutputRates = []int{8000, 16000, 22050, 24000, 44100, 48000}

// RealtimeProbeOutputRate names the probe that requests rate Hz output with
// [genai.RealtimeOptionAudio.OutputFormat] and speaks one short reply. The
// probes run last, in [RealtimeOutputRates] order, when the setup session
// outputs audio.
func RealtimeProbeOutputRate(rate int) RealtimeProbe {
	return RealtimeProbe(realtimeOutputRatePrefix + strconv.Itoa(rate))
}

// RealtimeProbeResult is the capability-gated outcome of one core probe.
type RealtimeProbeResult struct {
	Probe RealtimeProbe `json:"probe"`
	// Skipped reports that the session's reported capabilities exclude the probe.
	Skipped bool `json:"skipped,omitzero"`
	// Failed reports that the probe ran and did not pass. The image and
	// audio-tool probes are optional and report failure instead of failing the run.
	Failed bool `json:"failed,omitzero"`
	// Reason explains a skipped or failed probe.
	Reason string `json:"reason,omitzero"`
}

// RealtimeReport reports what [RunRealtime] observed.
type RealtimeReport struct {
	// Info describes the qualified session. It is not reported when the setup
	// probe failed.
	Info genai.RealtimeSessionInfo
	// Probes lists the core probes that passed, failed, or were skipped, in
	// execution order. Most failing probes are reported by the returned error
	// instead; the optional image and audio-tool probes report failure here.
	Probes []RealtimeProbeResult
	// OutputAudio reports that a probe observed nonempty audio output.
	OutputAudio bool
	// OutputText reports that a probe observed nonempty text output. Output
	// transcripts are not text output.
	OutputText bool
	// Reasoning reports that a probe observed reasoning content or reasoning
	// tokens. The reasoning mode is a session setting; this is its measured effect.
	Reasoning bool
	// InputTranscriptUnrequested reports that a session that did not request
	// input transcription sent a transcript of the user's speech.
	InputTranscriptUnrequested bool
	// InputTranscriptRequested reports that the session of
	// [RealtimeProbeInputTranscript], which requested input transcription, sent
	// a transcript of the user's speech.
	InputTranscriptRequested bool
	// InputTranscriptUsage reports that an input transcript carried usage of its
	// own, apart from the responses'.
	InputTranscriptUsage bool
	// OutputSampleRates lists the requested output rates other than the native
	// one at which a session opened and spoke, in ascending order.
	OutputSampleRates []int
	// CatalogVoiceSpoke reports that the session of [RealtimeProbeCatalogVoice]
	// spoke with an output transcript.
	CatalogVoiceSpoke bool
	// AsyncToolTurnEnded reports that a tool probe's turn ended after the call of
	// its [genai.RealtimeTool.Async] tool and before the result, and that the
	// result then started the answer.
	AsyncToolTurnEnded bool
	// AsyncToolTurnHeld reports that a tool probe's turn did not end within the
	// wait after the call of its async tool, or in the recording before the
	// result, and that the result then completed
	// the turn with the answer.
	AsyncToolTurnHeld bool
	// Usage accumulates non-cumulative usage snapshots and keeps the latest rate
	// limits. It is partial when the run fails. Duplicate response IDs are counted
	// once.
	Usage genai.Usage
}

// RealtimeReplay is implemented by a realtime session that replays a recording
// instead of talking to a live server.
type RealtimeReplay interface {
	// IsReplay reports whether the session replays a recording.
	IsReplay() bool
	// Drained returns a channel that is closed once Receive has yielded every
	// event recorded before the next input and waits for more. Call it after an
	// event that answers the last input.
	Drained() <-chan struct{}
}

// RealtimeProbeChecker is implemented by a provider that checks the probe
// outcomes of [RunRealtimeScenario], such as a recorder that compares a replay
// with the recorded run. A failed or skipped probe does not fail the scenario,
// so only the outcomes tell a probe that fails differently from the recording.
type RealtimeProbeChecker interface {
	// CheckRealtimeProbes receives the outcomes of a scenario whose probes all
	// ran, in execution order.
	CheckRealtimeProbes(probes []RealtimeProbeResult)
}

// WithRealtimeSessionName returns a copy of ctx that names the realtime
// session opened with it.
//
// The smoke runners name each session after the probe that opens it, so a
// recording provider can name its fixture after the session instead of the
// order of connection. name must be usable as a file name.
func WithRealtimeSessionName(ctx context.Context, name string) context.Context {
	return context.WithValue(ctx, realtimeSessionNameKey{}, name)
}

// RealtimeSessionName returns the name [WithRealtimeSessionName] attached to
// ctx, or "" when none is attached.
func RealtimeSessionName(ctx context.Context) string {
	s, _ := ctx.Value(realtimeSessionNameKey{}).(string)
	return s
}

// realtimeSessionNameKey is the context key of [WithRealtimeSessionName].
type realtimeSessionNameKey struct{}

// RunRealtime qualifies a realtime provider with the core probes.
//
// The runner opens one session without tools and qualifies it: setup validates
// Info, text and reuse qualify two complete turns that produce output,
// cancellation qualifies that a running response is interrupted, and audio
// qualifies synthesized speech input. A session without text input skips the
// text probe and runs reuse as a second audio turn after the audio probe; the
// output rate and catalog voice probes then speak their one-word request. A separate session qualifies image input
// by asking about a recorded image and requiring its answer, as text or as an
// output transcript. Separate sessions with tools qualify a text tool call and an
// audio tool call, including the model's answer after the tool results. The text
// probe requires a text answer; the audio probe requires a spoken answer. Their
// tool is [genai.RealtimeTool.Async]: before sending the result, each waits for
// the call's turn to end, and reports in AsyncToolTurnEnded or AsyncToolTurnHeld
// whether it did. When no session sent an input transcript unrequested, a last
// session requests input transcription for one audio turn; a provider that
// rejects the request skips it, and a session that sends no transcript fails it
// without failing the run. When the setup session outputs audio, one session
// per other rate in [RealtimeOutputRates] requests that output rate and asks for
// a one-word spoken reply; the rates that spoke are reported in
// OutputSampleRates, and a refused rate costs no session. A last session names
// a catalog voice the factory supplies and requires a spoken reply with an
// output transcript; a factory without one refuses it. Audio probes use
// recorded speech and are skipped
// when the session does not accept audio turns. A provider that rejects tools or omits ToolResults skips both tool
// probes; a provider that rejects one tool output modality skips only that probe.
// The image and audio-tool probes are optional: a failed probe is reported in
// Probes instead of failing the run. Probes the reported capabilities exclude are
// skipped instead of failing.
//
// A [genai.RealtimeTurnDuplex] session takes its audio without Commit, and each
// prompt is followed by 5 s of silence so the model's timeline reaches its
// reply. Its output audio, silence included, marks no output; text and output
// transcripts do. A session without [genai.RealtimeCapabilities.TurnEvents]
// emits no TurnDone: each turn ends once no text or output transcript arrives
// for 3 s after the first, 200 ms when the session replays a recording, and its
// tool probes bound each wait instead and report no async turn behavior.
//
// Every received event is validated with RealtimeContent.Validate. Provider
// error events, invalid content, a session that ends before the awaited event, a
// turn that ends without the output or tool call the probe expects, mismatched
// tool correlation, output after an interruption, and a cancel that never
// interrupts fail the run. Event kinds the runner does not handle, including
// provider-specific ones, are ignored. Each wait consumes at most 1000 events;
// a probe can wait more than once. Every call uses ctx, so the caller bounds wall
// clock time with a deadline. A session Close error is joined into the returned
// error.
//
// The returned report is partial when the run fails.
func RunRealtime(ctx context.Context, f RealtimeSessionFactory) (report RealtimeReport, err error) {
	// The core probes run without tools. The tool probes use separate sessions so
	// their tool instructions and text output cannot affect text or audio turns.
	s, err := f(ctx, RealtimeProbeSetup, nil)
	if err != nil {
		return report, fmt.Errorf("probe %s: %w", RealtimeProbeSetup, err)
	}
	closed := false
	defer func() {
		if !closed {
			err = errors.Join(err, s.Close())
		}
	}()
	info := s.Info()
	if err := info.Validate(); err != nil {
		return report, fmt.Errorf("probe %s: %w", RealtimeProbeSetup, err)
	}
	report.Info = info
	report.Probes = append(report.Probes, RealtimeProbeResult{Probe: RealtimeProbeSetup})
	ev := newRealtimeEvents(ctx, s, &report)
	defer ev.release()

	textInput := slices.Contains(info.InputModalities, genai.ModalityText)
	if !textInput {
		report.Probes = append(report.Probes, RealtimeProbeResult{Probe: RealtimeProbeText, Skipped: true, Reason: "session does not accept text input"})
	} else {
		if err := realtimeTurn(ctx, ev, s, RealtimeProbeText, realtimeTextPrompt); err != nil {
			return report, err
		}
		report.Probes = append(report.Probes, RealtimeProbeResult{Probe: RealtimeProbeText})
		if err := realtimeTurn(ctx, ev, s, RealtimeProbeReuse, realtimeReusePrompt); err != nil {
			return report, err
		}
		report.Probes = append(report.Probes, RealtimeProbeResult{Probe: RealtimeProbeReuse})
	}

	if !info.Capabilities.CancelResponse {
		report.Probes = append(report.Probes, RealtimeProbeResult{Probe: RealtimeProbeCancellation, Skipped: true, Reason: "session does not report CancelResponse"})
	} else {
		if err := realtimeCancel(ctx, ev, s); err != nil {
			return report, err
		}
		report.Probes = append(report.Probes, RealtimeProbeResult{Probe: RealtimeProbeCancellation})
	}

	if !realtimeAudioSupported(&info) {
		report.Probes = append(report.Probes, RealtimeProbeResult{Probe: RealtimeProbeAudio, Skipped: true, Reason: "session does not accept audio turns"})
		if !textInput {
			report.Probes = append(report.Probes, RealtimeProbeResult{Probe: RealtimeProbeReuse, Skipped: true, Reason: "session accepts neither text input nor audio turns"})
		}
	} else {
		if err := realtimeAudioTurn(ctx, ev, s, &info, speechFixtureOrange, RealtimeProbeAudio, false); err != nil {
			return report, err
		}
		report.Probes = append(report.Probes, RealtimeProbeResult{Probe: RealtimeProbeAudio})
		if !textInput {
			// Without text turns, a second audio turn qualifies session reuse.
			if err := realtimeAudioTurn(ctx, ev, s, &info, speechFixtureOrange, RealtimeProbeReuse, false); err != nil {
				return report, err
			}
			report.Probes = append(report.Probes, RealtimeProbeResult{Probe: RealtimeProbeReuse})
		}
	}

	if !slices.Contains(info.InputModalities, genai.ModalityImage) {
		report.Probes = append(report.Probes, RealtimeProbeResult{Probe: RealtimeProbeImage, Skipped: true, Reason: "session does not accept image input"})
	} else if is, ierr := f(ctx, RealtimeProbeImage, nil); ierr != nil {
		report.Probes = append(report.Probes, RealtimeProbeResult{Probe: RealtimeProbeImage, Skipped: true, Reason: ierr.Error()})
	} else {
		iinfo := is.Info()
		if ierr := iinfo.Validate(); ierr != nil {
			return report, errors.Join(fmt.Errorf("probe %s: %w", RealtimeProbeImage, ierr), is.Close())
		}
		iev := newRealtimeEvents(ctx, is, &report)
		res, ierr := realtimeImage(ctx, iev, is, &iinfo)
		iev.release()
		ierr = errors.Join(ierr, is.Close())
		if ierr != nil {
			return report, ierr
		}
		report.Probes = append(report.Probes, res)
	}

	ts, _, skipped, err := openRealtimeToolSession(ctx, f, RealtimeProbeTools)
	if err != nil {
		return report, err
	}
	if skipped != nil {
		report.Probes = append(report.Probes, *skipped)
	} else {
		tev := newRealtimeEvents(ctx, ts, &report)
		res, turnErr := realtimeTools(ctx, tev, ts)
		tev.release()
		if closeErr := ts.Close(); closeErr != nil {
			return report, errors.Join(turnErr, closeErr)
		}
		if turnErr != nil {
			res.Failed = true
			res.Reason = turnErr.Error()
		}
		report.Probes = append(report.Probes, res)
	}

	{
		as, ainfo, skipped, err := openRealtimeToolSession(ctx, f, RealtimeProbeAudioTool)
		if err != nil {
			return report, err
		}
		switch {
		case skipped != nil:
			report.Probes = append(report.Probes, *skipped)
		case !realtimeAudioSupported(&ainfo):
			if err := as.Close(); err != nil {
				return report, err
			}
			report.Probes = append(report.Probes, RealtimeProbeResult{Probe: RealtimeProbeAudioTool, Skipped: true, Reason: "audio-tool session does not accept audio turns"})
		default:
			aev := newRealtimeEvents(ctx, as, &report)
			turnErr := realtimeAudioTurn(ctx, aev, as, &ainfo, speechFixtureCode, RealtimeProbeAudioTool, true)
			aev.release()
			closeErr := as.Close()
			if closeErr != nil {
				return report, errors.Join(turnErr, closeErr)
			}
			if turnErr != nil {
				report.Probes = append(report.Probes, RealtimeProbeResult{Probe: RealtimeProbeAudioTool, Failed: true, Reason: turnErr.Error()})
			} else {
				report.Probes = append(report.Probes, RealtimeProbeResult{Probe: RealtimeProbeAudioTool})
			}
		}
	}
	// TODO: Add a resumption probe so the scoreboard reports reconnection
	// support: speak the audio-tool request, detach once the tool call arrives,
	// resume the session, then answer the call and require the answer.
	// providers/gemini TestClient/ResumeDuplexTool shows the flow. Resumption
	// is provider-specific (gemini.RealtimeOption.SessionResumption,
	// ResumeHandle, ResumeToolCalls); a portable genai resumption option, or a
	// factory hook to detach and resume, unblocks it.
	res, err := realtimeInputTranscript(ctx, f, &report)
	if err != nil {
		return report, err
	}
	report.Probes = append(report.Probes, res)
	for _, rate := range RealtimeOutputRates {
		if rate == info.OutputFormat.SampleRate {
			continue
		}
		res, err := realtimeOutputRate(ctx, f, &report, rate)
		if err != nil {
			return report, err
		}
		report.Probes = append(report.Probes, res)
	}
	res, err = realtimeCatalogVoice(ctx, f, &report)
	if err != nil {
		return report, err
	}
	report.Probes = append(report.Probes, res)
	return report, nil
}

// realtimeOutputRatePrompt asks for the shortest spoken reply.
const realtimeOutputRatePrompt = "Say hello. Use only one word."

// realtimeInputTranscriptWait bounds the wait for a requested transcript, which
// some providers send after the turn ends.
const realtimeInputTranscriptWait = 30 * time.Second

// RealtimeSupported reports whether the model accepts a realtime session.
//
// It opens one session with the default options, closes it, and returns the
// provider message when the model is turned down. A provider without the
// realtime capability reports false without a request. Use it to discover which
// models a realtime-capable provider serves before running the probes. The
// session is named "supported" with [WithRealtimeSessionName].
func RealtimeSupported(ctx context.Context, c genai.Provider) (ok bool, reason string, err error) {
	if !c.Capabilities().Realtime {
		return false, "provider does not support realtime", nil
	}
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	s, err := c.ConnectRealtime(WithRealtimeSessionName(ctx, "supported"), genai.RealtimeOptionInstructions("Reply with one word."))
	if err != nil {
		if ctx.Err() != nil {
			return false, "", fmt.Errorf("realtime setup: %w", err)
		}
		// The session opened, so its failure is the model's answer: a refusal, a
		// policy violation, or a broken connection. Only our own timeout leaves the
		// model unknown, because that is the harness giving up, not the model talking.
		if errors.Is(err, io.EOF) {
			// A recording with no frame has no words to quote.
			return false, "the session closed without a message", nil
		}
		return false, err.Error(), nil
	}
	if err := s.Close(); err != nil {
		return true, err.Error(), nil
	}
	return true, "", nil
}

// RunRealtimeScenario qualifies bidirectional realtime support for the
// provider's configured model.
//
// It requires the provider to implement ConnectRealtime. reason selects the
// reasoning mode the returned scenario declares; the mode is a session setting,
// so the probes verify its effect through Usage.ReasoningTokens and reasoning
// events instead of inferring it. The text tool probe requests
// text output; the audio tool probe requests audio output. The returned scenario
// declares the input kinds whose probes passed and audio or text output, and records the measured formats
// and capabilities the probes exercised. It returns the accumulated
// non-cumulative usage; usage is partial when the run fails. Realtime sessions
// are WebSocket conversations, not HTTP requests; provider tests record them
// separately. Audio turns are paced at playback speed unless the session
// reports through [RealtimeReplay] that it replays a recording.
// catalogVoice, when set, names a voice from the provider's voice-listing
// catalog for [RealtimeProbeCatalogVoice]; empty skips the probe.
// Each session is named after its probe with [WithRealtimeSessionName].
// When c, or a provider it wraps through [genai.ProviderUnwrap], implements
// [RealtimeProbeChecker], it receives the probe outcomes once every probe ran.
// A previously recorded tool result must keep passing. A model that never
// recorded one records a failed tool probe instead of failing the run. A Flaky
// result stays Flaky across later passes and failures.
func RunRealtimeScenario(ctx context.Context, c genai.Provider, reason bool, catalogVoice string) (scoreboard.Realtime, genai.Usage, error) {
	var usage genai.Usage
	model := c.ModelID()
	sc := scoreboard.Realtime{Models: []string{model}, Reason: reason, In: map[genai.Modality]scoreboard.ModalCapability{}}
	if model == "" {
		return sc, usage, errors.New("provider must have a model")
	}
	if !c.Capabilities().Realtime {
		return sc, usage, errors.New("provider does not support realtime")
	}
	ctx, cancel := context.WithTimeout(ctx, 2*time.Minute)
	defer cancel()
	report, err := RunRealtime(ctx, func(ctx context.Context, probe RealtimeProbe, tools []genai.RealtimeTool) (genai.RealtimeSession, error) {
		ctx = WithRealtimeSessionName(ctx, string(probe))
		instructions := "Follow the user's request exactly."
		if len(tools) != 0 {
			// LFM3-Audio and similar models need their documented text-only
			// function-calling system prompt to emit tool calls reliably.
			instructions = "List of tools:"
		}
		connOpts := []genai.RealtimeOption{genai.RealtimeOptionInstructions(instructions)}
		if rate := probe.OutputRate(); rate != 0 {
			connOpts = append(connOpts, &genai.RealtimeOptionAudio{OutputFormat: genai.AudioFormat{SampleRate: rate}})
		}
		var toolOpts []genai.RealtimeOption
		if len(tools) != 0 {
			toolOpts = []genai.RealtimeOption{&genai.RealtimeOptionTools{Tools: tools}}
		}
		switch probe {
		case RealtimeProbeImage, RealtimeProbeTools:
			// Text output is exact and cheap. A model that outputs audio only reports
			// its answer in an output transcript instead.
			if s, err := c.ConnectRealtime(ctx, slices.Concat(connOpts, []genai.RealtimeOption{genai.Modalities{genai.ModalityText}}, toolOpts)...); err == nil {
				return s, nil
			} else if _, ok := errors.AsType[*base.ErrNotSupported](err); !ok {
				return nil, err
			}
			connOpts = append(connOpts, genai.Modalities{genai.ModalityAudio}, &genai.RealtimeOptionAudio{OutputTranscription: true})
		case RealtimeProbeAudioTool:
			connOpts = append(connOpts, genai.Modalities{genai.ModalityAudio})
		case RealtimeProbeInputTranscript:
			connOpts = append(connOpts, &genai.RealtimeOptionAudio{InputTranscription: true})
		case RealtimeProbeCatalogVoice:
			if catalogVoice == "" {
				return nil, &base.ErrNotSupported{Options: []string{"RealtimeOptionAudio.Voice"}}
			}
			connOpts = append(connOpts, &genai.RealtimeOptionAudio{Voice: catalogVoice, OutputTranscription: true})
		case RealtimeProbeSetup, RealtimeProbeText, RealtimeProbeReuse, RealtimeProbeCancellation, RealtimeProbeAudio, RealtimeProbeTranscription:
		}
		return c.ConnectRealtime(ctx, slices.Concat(connOpts, toolOpts)...)
	})
	usage = report.Usage
	if err != nil {
		return sc, usage, err
	}
	for p := c; p != nil; {
		if k, ok := p.(RealtimeProbeChecker); ok {
			k.CheckRealtimeProbes(report.Probes)
			break
		}
		u, ok := p.(genai.ProviderUnwrap)
		if !ok {
			break
		}
		p = u.Unwrap()
	}
	if report.Reasoning != reason {
		internal.Logger(ctx).DebugContext(ctx, "realtime reasoning mode", "declared", reason, "measured", report.Reasoning)
	}
	for i := range report.Probes {
		if p := &report.Probes[i]; p.Failed {
			// A failure that is not a regression leaves the row unchanged, so the
			// log is where a recording run shows why the probe did not pass.
			internal.Logger(ctx).WarnContext(ctx, "realtime probe failed", "probe", p.Probe, "reason", p.Reason)
		}
	}
	previous := realtimePrevious(c, model)
	previousTools := scoreboard.False
	if previous != nil {
		previousTools = previous.Tools
	}
	tools := scoreboard.False
	if realtimeProbePassed(&report, RealtimeProbeTools) || realtimeProbePassed(&report, RealtimeProbeAudioTool) {
		tools = scoreboard.True
	}
	switch {
	case previousTools == scoreboard.Flaky:
		tools = scoreboard.Flaky
	case previousTools == scoreboard.True && tools == scoreboard.False:
		for i := range report.Probes {
			if report.Probes[i].Failed {
				return sc, usage, fmt.Errorf("tool result regressed: %s", report.Probes[i].Reason)
			}
		}
		return sc, usage, errors.New("tool result regressed")
	}
	// A session whose model never answered a tool call measured nothing; it must
	// not clear an async result that an earlier session measured.
	if previous != nil && previous.AsyncTools && !report.AsyncToolTurnEnded {
		if report.AsyncToolTurnHeld {
			return sc, usage, errors.New("async tools regressed: the turn waited for the result")
		}
		return sc, usage, errors.New("async tools regressed: no tool call was answered")
	}
	sc.Realtime = &scoreboard.RealtimeFunctionality{
		Cost:                 !report.Usage.Cost.IsZero(),
		InputSampleRate:      report.Info.InputFormat.SampleRate,
		OutputSampleRate:     report.Info.OutputFormat.SampleRate,
		CancelResponse:       realtimeProbePassed(&report, RealtimeProbeCancellation),
		Tools:                tools,
		ReportRateLimits:     len(report.Usage.Limits) != 0,
		ReportTokenUsage:     scoreboard.False,
		InputTranscriptUsage: report.InputTranscriptUsage,
		AsyncTools:           report.AsyncToolTurnEnded,
		OutputSampleRates:    report.OutputSampleRates,
		CatalogVoices:        report.CatalogVoiceSpoke,
	}
	switch {
	case report.InputTranscriptUnrequested:
		sc.Realtime.InputTranscript = scoreboard.InputTranscriptUnrequested
	case report.InputTranscriptRequested:
		sc.Realtime.InputTranscript = scoreboard.InputTranscriptRequested
	}
	if !isZeroUsage(&report.Usage) || report.Usage.SessionSeconds != 0 {
		sc.Realtime.ReportTokenUsage = scoreboard.True
	}
	if realtimeProbePassed(&report, RealtimeProbeText) {
		sc.In[genai.ModalityText] = scoreboard.ModalCapability{Inline: true}
	}
	if realtimeProbePassed(&report, RealtimeProbeAudio) {
		sc.In[genai.ModalityAudio] = scoreboard.ModalCapability{Inline: true}
	}
	if realtimeProbePassed(&report, RealtimeProbeImage) {
		sc.In[genai.ModalityImage] = scoreboard.ModalCapability{Inline: true}
	} else if realtimePreviousImage(c, model, reason) {
		for i := range report.Probes {
			if report.Probes[i].Probe == RealtimeProbeImage {
				return sc, usage, fmt.Errorf("image input regressed: %s", report.Probes[i].Reason)
			}
		}
		return sc, usage, errors.New("image input regressed")
	}
	sc.Out = map[genai.Modality]scoreboard.ModalCapability{}
	if report.OutputAudio {
		sc.Out[genai.ModalityAudio] = scoreboard.ModalCapability{Inline: true}
	}
	if report.OutputText {
		sc.Out[genai.ModalityText] = scoreboard.ModalCapability{Inline: true}
	}
	return sc, usage, nil
}

// realtimeCatalogVoice runs [RealtimeProbeCatalogVoice]. A refusal, before or
// at connection, skips it; a reply without audio or transcript fails it
// without failing the run.
func realtimeCatalogVoice(ctx context.Context, f RealtimeSessionFactory, report *RealtimeReport) (RealtimeProbeResult, error) {
	probe := RealtimeProbeCatalogVoice
	res := RealtimeProbeResult{Probe: probe}
	if report.Info.OutputFormat.SampleRate == 0 {
		res.Skipped = true
		res.Reason = "session does not output audio"
		return res, nil
	}
	s, err := f(ctx, probe, nil)
	if err != nil {
		return realtimeSetupFailure(probe, err), nil
	}
	info := s.Info()
	err = info.Validate()
	var ev *realtimeEvents
	if err == nil {
		ev = newRealtimeEvents(ctx, s, report)
		err = realtimeSpeak(ctx, ev, s, &info, probe)
		ev.release()
	}
	if cerr := s.Close(); cerr != nil {
		return res, errors.Join(err, cerr)
	}
	switch {
	case err != nil:
		res.Failed = true
		res.Reason = err.Error()
	case !ev.outputTranscript:
		res.Failed = true
		res.Reason = "no output transcript arrived"
	default:
		report.CatalogVoiceSpoke = true
	}
	return res, nil
}

// realtimeOutputRate runs the [RealtimeProbeOutputRate] probe of rate. A
// session that the provider refuses, before or at connection, skips it; a
// session that reports another rate or does not speak fails it without failing
// the run.
func realtimeOutputRate(ctx context.Context, f RealtimeSessionFactory, report *RealtimeReport, rate int) (RealtimeProbeResult, error) {
	probe := RealtimeProbeOutputRate(rate)
	res := RealtimeProbeResult{Probe: probe}
	if report.Info.OutputFormat.SampleRate == 0 {
		res.Skipped = true
		res.Reason = "session does not output audio"
		return res, nil
	}
	s, err := f(ctx, probe, nil)
	if err != nil {
		return realtimeSetupFailure(probe, err), nil
	}
	info := s.Info()
	if err = info.Validate(); err == nil && info.OutputFormat.SampleRate != rate {
		err = fmt.Errorf("probe %s: session reports %d Hz output", probe, info.OutputFormat.SampleRate)
	}
	if err == nil {
		ev := newRealtimeEvents(ctx, s, report)
		err = realtimeSpeak(ctx, ev, s, &info, probe)
		ev.release()
	}
	if cerr := s.Close(); cerr != nil {
		return res, errors.Join(err, cerr)
	}
	// A failed turn fails the probe, not the run.
	switch {
	case err != nil:
		res.Failed = true
		res.Reason = err.Error()
	default:
		report.OutputSampleRates = append(report.OutputSampleRates, rate)
	}
	return res, nil
}

// realtimeSpeak sends [realtimeOutputRatePrompt], or speaks a one-word request
// to a session that does not accept text, and requires audio before the turn
// completes.
func realtimeSpeak(ctx context.Context, ev *realtimeEvents, s genai.RealtimeSession, info *genai.RealtimeSessionInfo, probe RealtimeProbe) error {
	if slices.Contains(info.InputModalities, genai.ModalityText) {
		if err := realtimePrompt(ctx, s, &genai.RealtimeInputContent{Text: realtimeOutputRatePrompt, Generate: true}); err != nil {
			return fmt.Errorf("probe %s: %w", probe, err)
		}
	} else if err := realtimeSendSpeech(ctx, s, info, speechFixtureOrange, probe); err != nil {
		return err
	}
	if _, err := ev.await(probe, ev.outputAudio, realtimeAbort("turn completed without audio", genai.RealtimeEventGenerationDone, genai.RealtimeEventTurnDone)); err != nil {
		return err
	}
	return ev.awaitTurnEnd(probe, nil, nil)
}

// realtimeInputTranscript runs [RealtimeProbeInputTranscript] unless an earlier
// session already sent an input transcript unrequested.
func realtimeInputTranscript(ctx context.Context, f RealtimeSessionFactory, report *RealtimeReport) (RealtimeProbeResult, error) {
	res := RealtimeProbeResult{Probe: RealtimeProbeInputTranscript}
	if report.InputTranscriptUnrequested {
		res.Skipped = true
		res.Reason = "input transcripts arrive unrequested"
		return res, nil
	}
	if !realtimeAudioSupported(&report.Info) {
		res.Skipped = true
		res.Reason = "session does not accept audio turns"
		return res, nil
	}
	s, err := f(ctx, RealtimeProbeInputTranscript, nil)
	if err != nil {
		if _, ok := errors.AsType[*base.ErrNotSupported](err); ok {
			res.Skipped = true
			res.Reason = err.Error()
			return res, nil
		}
		return res, fmt.Errorf("probe %s: %w", RealtimeProbeInputTranscript, err)
	}
	info := s.Info()
	if err := info.Validate(); err != nil {
		return res, errors.Join(fmt.Errorf("probe %s: %w", RealtimeProbeInputTranscript, err), s.Close())
	}
	tctx, cancel := context.WithTimeout(ctx, realtimeInputTranscriptWait)
	defer cancel()
	ev := newRealtimeEvents(tctx, s, report)
	ev.requested = true
	err = realtimeAudioTurn(tctx, ev, s, &info, speechFixtureOrange, RealtimeProbeInputTranscript, false)
	// A turn without TurnDone consumes the transcript until the stream goes
	// quiet; a provider that streams only deltas never sends a final one.
	if err == nil && !ev.inputFinal && ev.quiet == 0 {
		// A replay delivers the rest of the recording at once, so a transcript
		// the recorded run waited for in vain is missing after the quiet window.
		var timer <-chan time.Time
		if ev.replay != nil {
			t := time.NewTimer(realtimeReplayQuiet)
			defer t.Stop()
			timer = t.C
		}
		var timedOut bool
		_, timedOut, err = ev.awaitUntil(RealtimeProbeInputTranscript, timer, nil, func(e *genai.RealtimeEvent) bool {
			return e.Kind == genai.RealtimeEventTranscriptInput && e.Content.Final
		}, nil)
		// A live wait ends at the deadline of tctx instead. Both mean that the
		// transcript never came, so a replay reports what the recording did.
		if timedOut || (err != nil && tctx.Err() != nil && ctx.Err() == nil) {
			err = fmt.Errorf("probe %s: no final input transcript", RealtimeProbeInputTranscript)
		}
	}
	ev.release()
	if cerr := s.Close(); cerr != nil {
		return res, errors.Join(err, cerr)
	}
	// A transcript is the measurement even when the turn around it failed.
	switch {
	case !report.InputTranscriptRequested:
		res.Failed = true
		res.Reason = "no input transcript arrived"
		if err != nil {
			res.Reason += ": " + err.Error()
		}
	case err != nil:
		res.Failed = true
		res.Reason = err.Error()
	}
	return res, nil
}

// realtimeProbePassed reports whether the named probe ran and passed.
func realtimeProbePassed(report *RealtimeReport, probe RealtimeProbe) bool {
	for i := range report.Probes {
		if report.Probes[i].Probe == probe {
			return !report.Probes[i].Skipped && !report.Probes[i].Failed
		}
	}
	return false
}

// realtimePreviousImage reports whether a scoreboard already records inline
// image input for the model in the reasoning mode reason selects.
func realtimePreviousImage(c genai.Provider, model string, reason bool) bool {
	score := c.Scoreboard()
	for i := range score.Realtime {
		s := &score.Realtime[i]
		if s.Realtime != nil && s.Reason == reason && slices.Contains(s.Models, model) {
			return s.In[genai.ModalityImage].Inline
		}
	}
	return false
}

// realtimePrevious returns the realtime functionality a scoreboard already
// records for model, or nil.
func realtimePrevious(c genai.Provider, model string) *scoreboard.RealtimeFunctionality {
	score := c.Scoreboard()
	for i := range score.Realtime {
		s := &score.Realtime[i]
		if s.Realtime != nil && slices.Contains(s.Models, model) {
			return s.Realtime
		}
	}
	return nil
}

// errRealtimeEnded reports a session whose events ended before a wait was
// satisfied.
var errRealtimeEnded = errors.New("session ended before the awaited event")

// realtimeEventBudget bounds the events one wait consumes so a stalled or chatty
// session fails instead of running until the caller's deadline.
const realtimeEventBudget = 1000

const (
	realtimeTextPrompt   = "Say hello. Use only one word."
	realtimeReusePrompt  = "Say goodbye. Use only one word."
	realtimeToolPrompt   = "What is the access code? Call lookup_code, then use its result. Reply with only the code."
	realtimeToolName     = "lookup_code"
	realtimeToolResult   = `{"code":"violet seven"}`
	realtimeToolCode     = "violet seven"
	realtimeCancelPrompt = "Count slowly from one to one hundred. Say each number as a separate word."
	realtimeImagePrompt  = "What fruit is it? Reply with only one word."
	realtimeImageAnswer  = "banana"
)

// realtimeToolDefs returns the session tools the tool probe expects. The tool is
// async so that the tool probes also measure whether the provider honors
// genai.RealtimeTool.Async; a provider that ignores it sends the same request.
func realtimeToolDefs() []genai.RealtimeTool {
	return []genai.RealtimeTool{{
		Name:                realtimeToolName,
		Description:         "Look up the current access code",
		InputSchemaOverride: genai.JSONSchema(`{"type":"object","properties":{}}`),
		Async:               true,
	}}
}

// realtimeAsyncToolWait bounds the wait for the call's turn to end before the
// tool probes send the result; a replay waits for [RealtimeReplay] to drain
// instead. In a session without TurnEvents, which ends no turn, it bounds the
// wait for the call and for the answer. A replayed recording delivers every
// event that preceded the next command at once, so there it needs only
// realtimeAsyncToolReplayWait.
var (
	realtimeAsyncToolWait       = 15 * time.Second
	realtimeAsyncToolReplayWait = 3 * time.Second
)

// realtimeQuiet ends a turn of a session without TurnEvents once no output
// arrived for that long after its first output. A replayed recording delivers
// every event that preceded the next command at once, then waits for that
// command, so the stream goes quiet as soon as the recorded turn is consumed
// and realtimeReplayQuiet only needs to exceed local delivery jitter.
var (
	realtimeQuiet       = 3 * time.Second
	realtimeReplayQuiet = 200 * time.Millisecond
)

// realtimeDuplexTail is the silence streamed after each prompt to a duplex
// session. GPT-Live advances its timeline only as input audio arrives: a prompt
// followed by no audio stays unanswered. A fixed length, rather than streaming
// until the reply ends, keeps the commands of a replayed recording in step.
const realtimeDuplexTail = 5 * time.Second

// realtimeDuplexToolTail is the silence streamed after tool results to a duplex
// session. It is longer than realtimeDuplexTail because the backend resumes
// before the model can speak the result.
const realtimeDuplexToolTail = 10 * time.Second

// realtimeDuplexSilence returns d of mono PCM16 silence at rate Hz.
func realtimeDuplexSilence(rate int, d time.Duration) []byte {
	return make([]byte, int(d/time.Millisecond)*rate/1000*2)
}

// realtimePrompt sends in, which requests a reply. A duplex session then
// receives realtimeDuplexTail of silence, or realtimeDuplexToolTail after tool
// results.
func realtimePrompt(ctx context.Context, s genai.RealtimeSession, in *genai.RealtimeInputContent) error {
	if err := s.Send(ctx, *in); err != nil {
		return err
	}
	info := s.Info()
	if info.TurnDetection != genai.RealtimeTurnDuplex {
		return nil
	}
	tail := realtimeDuplexTail
	if in.ToolResults != nil {
		tail = realtimeDuplexToolTail
	}
	rate := info.InputFormat.SampleRate
	return sendRealtimeAudio(ctx, s, realtimeDuplexSilence(rate, tail), rate, pacedAudio(s, &info), false, false)
}

// realtimeTurn sends one text turn and requires output before the turn completes.
func realtimeTurn(ctx context.Context, ev *realtimeEvents, s genai.RealtimeSession, probe RealtimeProbe, text string) error {
	if err := realtimePrompt(ctx, s, &genai.RealtimeInputContent{Text: text, Generate: true}); err != nil {
		return fmt.Errorf("probe %s: %w", probe, err)
	}
	if _, err := ev.await(probe, ev.generating, realtimeAbort("turn completed without audio or text output", genai.RealtimeEventGenerationDone, genai.RealtimeEventTurnDone)); err != nil {
		return err
	}
	return ev.awaitTurnEnd(probe, nil, nil)
}

// realtimeAudioSupported reports whether the session accepts an audio turn.
func realtimeAudioSupported(info *genai.RealtimeSessionInfo) bool {
	return realtimeListens(info) || info.Capabilities.AudioCommit
}

// realtimeListens reports whether the model decides from the audio stream
// when the user finished speaking, so audio arrives without Commit.
func realtimeListens(info *genai.RealtimeSessionInfo) bool {
	return info.TurnDetection == genai.RealtimeTurnServer || info.TurnDetection == genai.RealtimeTurnDuplex
}

// pacedAudio reports whether audio turns sent to s must be paced at playback
// speed. Only a live session that listens to the stream needs real-time
// arrival to close an utterance; a replayed recording does not.
func pacedAudio(s genai.RealtimeSession, info *genai.RealtimeSessionInfo) bool {
	if r, ok := s.(RealtimeReplay); ok && r.IsReplay() {
		return false
	}
	return realtimeListens(info)
}

// sendRealtimeAudio sends audio in 100 ms chunks, as live APIs expect. Server
// VAD also needs the chunks paced at playback speed to detect silence. The last
// chunk commits when the session supports it and optionally requests a reply.
func sendRealtimeAudio(ctx context.Context, s genai.RealtimeSession, audio []byte, rate int, paced, commit, generate bool) error {
	chunk := max(2, rate/10*2)
	for len(audio) != 0 {
		n := min(chunk, len(audio))
		last := len(audio) == n
		if err := s.Send(ctx, genai.RealtimeInputContent{Audio: audio[:n], Commit: last && commit, Generate: last && generate}); err != nil {
			return err
		}
		audio = audio[n:]
		if paced && len(audio) != 0 {
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-time.After(100 * time.Millisecond):
			}
		}
	}
	return nil
}

// realtimeSendSpeech sends one synthesized utterance and ends the turn.
func realtimeSendSpeech(ctx context.Context, s genai.RealtimeSession, info *genai.RealtimeSessionInfo, fixture speechFixture, probe RealtimeProbe) error {
	rate := info.InputFormat.SampleRate
	audio, err := speech(ctx, fixture, rate)
	if err != nil {
		return fmt.Errorf("probe %s: synthesize audio: %w", probe, err)
	}
	if len(audio) == 0 || len(audio)%2 != 0 {
		return fmt.Errorf("probe %s: synthesized audio must contain nonempty PCM16 samples", probe)
	}
	manual := info.TurnDetection == genai.RealtimeTurnManual
	if manual && !info.Capabilities.AudioCommit {
		return fmt.Errorf("probe %s: session does not accept manual audio turns", probe)
	}
	switch info.TurnDetection {
	case genai.RealtimeTurnServer:
		// Give the model 500 ms of silence to close the utterance. Padding in
		// whole samples keeps PCM16 valid for odd sample rates.
		audio = append(audio, make([]byte, (rate/2)*2)...)
	case genai.RealtimeTurnDuplex:
		audio = append(audio, realtimeDuplexSilence(rate, realtimeDuplexTail)...)
	case genai.RealtimeTurnManual:
	}
	if err := sendRealtimeAudio(ctx, s, audio, rate, pacedAudio(s, info), info.Capabilities.AudioCommit, manual); err != nil {
		return fmt.Errorf("probe %s: %w", probe, err)
	}
	return nil
}

// realtimeAudioTurn sends one synthesized audio turn.
func realtimeAudioTurn(ctx context.Context, ev *realtimeEvents, s genai.RealtimeSession, info *genai.RealtimeSessionInfo, fixture speechFixture, probe RealtimeProbe, expectTool bool) error {
	if err := realtimeSendSpeech(ctx, s, info, fixture, probe); err != nil {
		return err
	}
	if expectTool {
		calls, err := ev.awaitToolCalls(probe)
		if err != nil {
			return err
		}
		return realtimeToolResults(ctx, ev, s, &calls, probe, true)
	}
	if _, err := ev.await(probe, ev.generating, realtimeAbort("turn completed without audio or text output", genai.RealtimeEventGenerationDone, genai.RealtimeEventTurnDone)); err != nil {
		return err
	}
	return ev.awaitTurnEnd(probe, nil, nil)
}

// realtimeImage qualifies that the session accepts an inline image and answers a
// question about it, using text output or an output transcript. A session
// without text input gets the image alone, then the question spoken. A provider
// error during the turn records a failed probe and leaves the run going.
func realtimeImage(ctx context.Context, ev *realtimeEvents, s genai.RealtimeSession, info *genai.RealtimeSessionInfo) (RealtimeProbeResult, error) {
	res := RealtimeProbeResult{Probe: RealtimeProbeImage}
	data, err := scoreboard.TestdataFiles.ReadFile("testdata/image.jpg")
	if err != nil {
		return res, fmt.Errorf("probe %s: read image: %w", RealtimeProbeImage, err)
	}
	in := genai.RealtimeInputContent{Doc: genai.Doc{Src: bytes.NewReader(data), Filename: "image.jpg"}}
	spoken := !slices.Contains(info.InputModalities, genai.ModalityText)
	if !spoken {
		in.Text = realtimeImagePrompt
		in.Generate = true
	}
	err = realtimePrompt(ctx, s, &in)
	if err == nil && spoken {
		err = realtimeSendSpeech(ctx, s, info, speechFixtureFruit, RealtimeProbeImage)
	}
	if err != nil {
		if _, ok := errors.AsType[*base.ErrNotSupported](err); ok {
			res.Skipped = true
			res.Reason = err.Error()
			return res, nil
		}
		return res, fmt.Errorf("probe %s: %w", RealtimeProbeImage, err)
	}
	var text, transcript strings.Builder
	answered := false
	collect := func(e *genai.RealtimeEvent) {
		switch e.Kind {
		case genai.RealtimeEventContentText, genai.RealtimeEventTranscriptOutput:
			if e.Content.Text == "" {
				return
			}
			sink := &text
			if e.Kind == genai.RealtimeEventTranscriptOutput {
				sink = &transcript
			}
			if e.Content.Final {
				sink.Reset()
			}
			sink.WriteString(e.Content.Text)
			answered = true
		default:
		}
	}
	interrupted := realtimeAbort("image turn was interrupted", genai.RealtimeEventInterrupted)
	var first genai.RealtimeEvent
	first, err = ev.await(RealtimeProbeImage, func(e *genai.RealtimeEvent) bool {
		collect(e)
		return realtimeTurnDone(e) || ev.generating(e)
	}, interrupted)
	if err == nil && !realtimeTurnDone(&first) {
		err = ev.awaitTurnEnd(RealtimeProbeImage, collect, interrupted)
	}
	if err != nil {
		if perr, ok := errors.AsType[*genai.RealtimeError](err); ok {
			res.Failed = true
			res.Reason = "provider rejected image input: " + perr.Error()
			return res, nil
		}
		return res, err
	}
	if !answered {
		res.Failed = true
		res.Reason = "image turn completed without text or spoken output"
		return res, nil
	}
	answer := text.String()
	if answer == "" {
		answer = transcript.String()
	}
	if got := realtimeNormalizeAnswer(answer); got != realtimeImageAnswer {
		res.Failed = true
		res.Reason = fmt.Sprintf("image answer %q does not name %q", got, realtimeImageAnswer)
	}
	return res, nil
}

// openRealtimeToolSession opens a tool probe session. A session that did not
// open or accepts no tool results yields the probe's result instead.
func openRealtimeToolSession(ctx context.Context, f RealtimeSessionFactory, probe RealtimeProbe) (_ genai.RealtimeSession, _ genai.RealtimeSessionInfo, done *RealtimeProbeResult, _ error) {
	s, err := f(ctx, probe, realtimeToolDefs())
	if err != nil {
		res := realtimeSetupFailure(probe, err)
		return nil, genai.RealtimeSessionInfo{}, &res, nil
	}
	info := s.Info()
	if err := info.Validate(); err != nil {
		return nil, info, nil, errors.Join(fmt.Errorf("probe %s: %w", probe, err), s.Close())
	}
	if !info.Capabilities.ToolResults {
		return nil, info, &RealtimeProbeResult{Probe: probe, Skipped: true, Reason: "session does not report ToolResults"}, s.Close()
	}
	return s, info, nil, nil
}

// realtimeSetupFailure classifies a probe session the factory did not open. A
// refusal before dialing or a close by the server is a skipped capability; any
// other error, such as a server error event rejecting the setup, fails the
// probe.
func realtimeSetupFailure(probe RealtimeProbe, err error) RealtimeProbeResult {
	_, unsupported := errors.AsType[*base.ErrNotSupported](err)
	_, closed := errors.AsType[*realtime.CloseError](err)
	return RealtimeProbeResult{Probe: probe, Skipped: unsupported || closed, Failed: !unsupported && !closed, Reason: err.Error()}
}

// realtimeTools qualifies a tool call and the tool results sent back for it.
func realtimeTools(ctx context.Context, ev *realtimeEvents, s genai.RealtimeSession) (RealtimeProbeResult, error) {
	res := RealtimeProbeResult{Probe: RealtimeProbeTools}
	if err := realtimePrompt(ctx, s, &genai.RealtimeInputContent{Text: realtimeToolPrompt, Generate: true}); err != nil {
		if _, ok := errors.AsType[*base.ErrNotSupported](err); ok {
			res.Skipped = true
			res.Reason = err.Error()
			return res, nil
		}
		return res, fmt.Errorf("probe %s: %w", RealtimeProbeTools, err)
	}
	calls, err := ev.awaitToolCalls(RealtimeProbeTools)
	if err != nil {
		return res, err
	}
	return res, realtimeToolResults(ctx, ev, s, &calls, RealtimeProbeTools, false)
}

// realtimeToolResults validates and sends one correlated result batch, then
// requires the model's answer to the result. wantAudio requires a spoken
// answer; otherwise the answer is text, or the output transcript of a session
// that outputs audio only.
func realtimeToolResults(ctx context.Context, ev *realtimeEvents, s genai.RealtimeSession, calls *genai.RealtimeEvent, probe RealtimeProbe, wantAudio bool) error {
	if len(calls.Content.ToolCalls) == 0 {
		return fmt.Errorf("probe %s: tool_calls event carried no call", probe)
	}
	results := make([]genai.ToolCallResult, len(calls.Content.ToolCalls))
	seen := make(map[string]struct{}, len(results))
	for i := range calls.Content.ToolCalls {
		call := &calls.Content.ToolCalls[i]
		if call.Name != realtimeToolName {
			return fmt.Errorf("probe %s: mismatched tool correlation: got tool %q, want %q", probe, call.Name, realtimeToolName)
		}
		if call.ID == "" {
			return fmt.Errorf("probe %s: mismatched tool correlation: call %q has no ID", probe, call.Name)
		}
		if _, ok := seen[call.ID]; ok {
			return fmt.Errorf("probe %s: mismatched tool correlation: duplicate call ID %q", probe, call.ID)
		}
		seen[call.ID] = struct{}{}
		if err := call.Validate(); err != nil {
			return fmt.Errorf("probe %s: tool call %q: %w", probe, call.ID, err)
		}
		results[i] = genai.ToolCallResult{ID: call.ID, Name: call.Name, Result: realtimeToolResult}
	}
	if ev.quiet != 0 {
		// A session without TurnEvents has no turn to hold or end: the
		// backend waits for the result while the model keeps talking.
		if err := realtimePrompt(ctx, s, &genai.RealtimeInputContent{ToolResults: results, Generate: true}); err != nil {
			return fmt.Errorf("probe %s: %w", probe, err)
		}
		return realtimeToolAnswer(probe, ev, calls, wantAudio)
	}
	// The tool is async: a provider that honors it ends the turn before the
	// result, and the result starts the answer. One that does not holds the turn
	// open until the result.
	var timer <-chan time.Time
	var drained <-chan struct{}
	if ev.replay != nil {
		drained = ev.replay.Drained()
	} else {
		t := time.NewTimer(realtimeAsyncToolWait)
		defer t.Stop()
		timer = t.C
	}
	_, held, err := ev.awaitUntil(probe, timer, drained, realtimeTurnDone, nil)
	if err != nil {
		return err
	}
	if err := s.Send(ctx, genai.RealtimeInputContent{ToolResults: results, Generate: true}); err != nil {
		return fmt.Errorf("probe %s: %w", probe, err)
	}
	if err := realtimeToolAnswer(probe, ev, calls, wantAudio); err != nil {
		return err
	}
	if held {
		ev.report.AsyncToolTurnHeld = true
	} else {
		ev.report.AsyncToolTurnEnded = true
	}
	return nil
}

// realtimeToolAnswer consumes the turn that answers a tool result and requires
// the access code in its output. Output after the tool call is the answer,
// whatever its response ID: a provider whose turn spans the tool round trip,
// such as Gemini Live, answers within the tool-call response. A provider that
// ends the tool-call response may leave its TurnDone queued before the answer;
// the first await skips it.
func realtimeToolAnswer(probe RealtimeProbe, ev *realtimeEvents, calls *genai.RealtimeEvent, wantAudio bool) error {
	var text, transcript strings.Builder
	sawAudio := false
	queued := func(e *genai.RealtimeEvent) bool {
		return calls.ResponseID != "" && e.ResponseID == calls.ResponseID
	}
	collect := func(e *genai.RealtimeEvent) {
		switch e.Kind {
		case genai.RealtimeEventContentAudio:
			sawAudio = sawAudio || len(e.Content.Audio) != 0
		case genai.RealtimeEventTranscriptOutput:
			if e.Content.Text != "" {
				if e.Content.Final {
					transcript.Reset()
				}
				transcript.WriteString(e.Content.Text)
			}
		case genai.RealtimeEventContentText:
			if e.Content.Text != "" {
				if e.Content.Final {
					text.Reset()
				}
				text.WriteString(e.Content.Text)
			}
		case genai.RealtimeEventContentReasoning, genai.RealtimeEventError, genai.RealtimeEventGenerationDone, genai.RealtimeEventInputSpeechEnd, genai.RealtimeEventInputSpeechStart, genai.RealtimeEventTranscriptInput, genai.RealtimeEventTranscriptInputInterim, genai.RealtimeEventInterrupted, genai.RealtimeEventPeerRenegotiate, genai.RealtimeEventProvider, genai.RealtimeEventContentToolCalls, genai.RealtimeEventToolCallsCancelled, genai.RealtimeEventTurnDone, genai.RealtimeEventUsage:
		}
	}
	if ev.quiet != 0 {
		// The model may speak filler before the answer, and the session ends
		// no turn: wait for the answer in the transcript, then for quiet.
		timer := time.NewTimer(ev.toolWait())
		defer timer.Stop()
		_, timedOut, err := ev.awaitUntil(probe, timer.C, nil, func(e *genai.RealtimeEvent) bool {
			collect(e)
			return realtimeHasToolAnswer(transcript.String() + text.String())
		}, nil)
		if err != nil {
			return err
		}
		if timedOut {
			return fmt.Errorf("probe %s: tool result transcript %q does not contain %q before the tool wait ended", probe, transcript.String()+text.String(), realtimeToolCode)
		}
		return ev.awaitTurnEnd(probe, nil, nil)
	}
	started := false
	_, err := ev.await(probe, func(e *genai.RealtimeEvent) bool {
		collect(e)
		if wantAudio {
			started = len(e.Content.Audio) != 0 || (e.Kind == genai.RealtimeEventTranscriptOutput && e.Content.Text != "")
		} else {
			started = (e.Kind == genai.RealtimeEventContentText || e.Kind == genai.RealtimeEventTranscriptOutput) && e.Content.Text != ""
		}
		return started || e.Kind == genai.RealtimeEventTurnDone && !queued(e)
	}, realtimeAbort("tool result answer was interrupted", genai.RealtimeEventInterrupted))
	if err != nil {
		return err
	}
	if !started {
		if wantAudio {
			return fmt.Errorf("probe %s: tool result turn completed without spoken output", probe)
		}
		return fmt.Errorf("probe %s: tool result turn completed without text output", probe)
	}
	_, err = ev.await(probe, func(e *genai.RealtimeEvent) bool {
		collect(e)
		return e.Kind == genai.RealtimeEventTurnDone
	}, realtimeAbort("tool result answer was interrupted", genai.RealtimeEventInterrupted))
	if err != nil {
		return err
	}
	if wantAudio {
		if !sawAudio {
			return fmt.Errorf("probe %s: tool result answer had no spoken output", probe)
		}
		if transcript.Len() != 0 && !realtimeHasToolAnswer(transcript.String()) {
			return fmt.Errorf("probe %s: tool result transcript %q does not contain %q", probe, transcript.String(), realtimeToolCode)
		}
		return nil
	}
	if !realtimeHasToolAnswer(text.String()) && !realtimeHasToolAnswer(transcript.String()) {
		return fmt.Errorf("probe %s: tool result text %q does not contain %q", probe, text.String()+transcript.String(), realtimeToolCode)
	}
	return nil
}

// realtimeNormalizeAnswer lowercases s and reduces it to single-space separated
// words, so an answer comparison ignores punctuation and casing.
func realtimeNormalizeAnswer(s string) string {
	normalize := func(r rune) rune {
		switch {
		case r >= 'a' && r <= 'z', r >= '0' && r <= '9':
			return r
		case r >= 'A' && r <= 'Z':
			return r + ('a' - 'A')
		default:
			return ' '
		}
	}
	return strings.Join(strings.Fields(strings.Map(normalize, s)), " ")
}

// realtimeHasToolAnswer reports whether s contains the expected tool answer,
// with its number spelled out or as a digit.
func realtimeHasToolAnswer(s string) bool {
	n := realtimeNormalizeAnswer(s)
	return strings.Contains(n, realtimeToolCode) || strings.Contains(n, "violet 7")
}

// realtimeCancel qualifies that a cancel interrupts a generating response.
func realtimeCancel(ctx context.Context, ev *realtimeEvents, s genai.RealtimeSession) error {
	if err := realtimePrompt(ctx, s, &genai.RealtimeInputContent{Text: realtimeCancelPrompt, Generate: true}); err != nil {
		return fmt.Errorf("probe %s: %w", RealtimeProbeCancellation, err)
	}
	if _, err := ev.await(RealtimeProbeCancellation, ev.generating, realtimeAbort("turn completed without audio or text output", genai.RealtimeEventGenerationDone, genai.RealtimeEventTurnDone)); err != nil {
		return err
	}
	if err := s.Send(ctx, genai.RealtimeCancel{}); err != nil {
		return fmt.Errorf("probe %s: %w", RealtimeProbeCancellation, err)
	}
	if _, err := ev.await(RealtimeProbeCancellation, realtimeInterrupted, realtimeAbort("turn completed without interruption after cancel", genai.RealtimeEventTurnDone)); err != nil {
		return err
	}
	// The turn must drain to its end without further output.
	return ev.awaitTurnEnd(RealtimeProbeCancellation, nil, realtimeAbort("output after interruption", genai.RealtimeEventContentAudio, genai.RealtimeEventTranscriptOutput, genai.RealtimeEventContentText))
}

// realtimePulled is the result of one pull from the session's events.
type realtimePulled struct {
	ev  genai.RealtimeEvent
	err error
	ok  bool
}

// realtimeEvents pulls validated events from one session.
type realtimeEvents struct {
	next     func() (genai.RealtimeEvent, error, bool)
	stop     func()
	cancel   context.CancelFunc
	report   *RealtimeReport
	usageIDs map[string]struct{}
	// inflight holds a pull that outlived a bounded wait; the next pull takes
	// its result.
	inflight chan realtimePulled
	// requested reports that the session requested input transcription.
	requested bool
	// inputFinal reports that a final input transcript arrived; it carries the
	// transcription usage, when there is any.
	inputFinal bool
	// outputTranscript reports that a nonempty output transcript arrived.
	outputTranscript bool
	// audio reports that nonempty output audio arrived.
	audio bool
	// continuous reports a [genai.RealtimeTurnDuplex] session, whose output
	// audio streams silence while the model does not speak.
	continuous bool
	// quiet is the window without output that ends a turn of a session
	// without [genai.RealtimeCapabilities.TurnEvents]. It is zero for sessions
	// that emit TurnDone.
	quiet time.Duration
	// replay is set when the session replays a recording.
	replay RealtimeReplay
}

// newRealtimeEvents starts consuming the session's events.
func newRealtimeEvents(ctx context.Context, s genai.RealtimeSession, report *RealtimeReport) *realtimeEvents {
	ctx, cancel := context.WithCancel(ctx)
	next, stop := iter.Pull2(s.Receive(ctx))
	info := s.Info()
	e := &realtimeEvents{next: next, stop: stop, cancel: cancel, report: report, usageIDs: make(map[string]struct{}), continuous: info.TurnDetection == genai.RealtimeTurnDuplex}
	if r, ok := s.(RealtimeReplay); ok && r.IsReplay() {
		e.replay = r
	}
	if !info.Capabilities.TurnEvents {
		e.quiet = realtimeQuiet
		if e.replay != nil {
			e.quiet = realtimeReplayQuiet
		}
	}
	return e
}

// awaitToolCalls returns the next tool call batch. A non-blocking provider may
// finish filler utterances before it emits the call; GenerationDone describes
// that filler, not a completed request. A session without TurnEvents has no
// TurnDone to abort on, so its wait is bounded instead.
func (e *realtimeEvents) awaitToolCalls(probe RealtimeProbe) (genai.RealtimeEvent, error) {
	if e.quiet == 0 {
		return e.await(probe, realtimeToolCalls, realtimeAbort("turn completed without a tool call", genai.RealtimeEventTurnDone))
	}
	timer := time.NewTimer(e.toolWait())
	defer timer.Stop()
	calls, timedOut, err := e.awaitUntil(probe, timer.C, nil, realtimeToolCalls, nil)
	if timedOut {
		return calls, fmt.Errorf("probe %s: no tool call before the tool wait ended", probe)
	}
	return calls, err
}

// toolWait bounds the tool waits of a session without TurnEvents. It is
// realtimeAsyncToolWait, or realtimeAsyncToolReplayWait for a replayed
// recording.
func (e *realtimeEvents) toolWait() time.Duration {
	if e.replay != nil {
		return realtimeAsyncToolReplayWait
	}
	return realtimeAsyncToolWait
}

// release stops consuming events. It cancels a pull left by a bounded wait.
func (e *realtimeEvents) release() {
	e.cancel()
	if e.inflight != nil {
		<-e.inflight
		e.inflight = nil
	}
	e.stop()
}

// pull returns the next event, or timedOut when timer fires or drained closes
// first. A nil channel sets no such bound. The pull that outlives a timeout stays in flight for the
// next call.
func (e *realtimeEvents) pull(timer <-chan time.Time, drained <-chan struct{}) (p realtimePulled, timedOut bool) {
	if e.inflight == nil {
		if timer == nil && drained == nil {
			ev, err, ok := e.next()
			return realtimePulled{ev: ev, err: err, ok: ok}, false
		}
		ch := make(chan realtimePulled, 1)
		go func() {
			ev, err, ok := e.next()
			ch <- realtimePulled{ev: ev, err: err, ok: ok}
		}()
		e.inflight = ch
	}
	select {
	case p = <-e.inflight:
		e.inflight = nil
		return p, false
	case <-timer:
		return p, true
	case <-drained:
		// The session asked for more after every recorded event was consumed, so
		// no event is ready at the same time.
		return p, true
	}
}

// await returns the first event matching match. abort rejects an event that ends
// the wait early; it runs before match, so it wins over a matching event.
func (e *realtimeEvents) await(probe RealtimeProbe, match func(*genai.RealtimeEvent) bool, abort func(*genai.RealtimeEvent) error) (genai.RealtimeEvent, error) {
	ev, _, err := e.awaitUntil(probe, nil, nil, match, abort)
	return ev, err
}

// awaitTurnEnd consumes the rest of the current turn, through TurnDone. A
// session without TurnEvents has no TurnDone: its turn ends once no output
// arrives for the quiet window, so trailing output never reaches the next
// probe, or when the session ends. Call it after the turn's first output.
// visit, when set, sees every consumed event; abort works as in await.
func (e *realtimeEvents) awaitTurnEnd(probe RealtimeProbe, visit func(*genai.RealtimeEvent), abort func(*genai.RealtimeEvent) error) error {
	if e.quiet == 0 {
		_, err := e.await(probe, func(ev *genai.RealtimeEvent) bool {
			if visit != nil {
				visit(ev)
			}
			return realtimeTurnDone(ev)
		}, abort)
		return err
	}
	timer := time.NewTimer(e.quiet)
	defer timer.Stop()
	for range realtimeEventBudget {
		_, quiet, err := e.awaitUntil(probe, timer.C, nil, func(ev *genai.RealtimeEvent) bool {
			if visit != nil {
				visit(ev)
			}
			return e.generating(ev)
		}, abort)
		if quiet || errors.Is(err, errRealtimeEnded) {
			return nil
		}
		if err != nil {
			return err
		}
		timer.Reset(e.quiet)
	}
	return fmt.Errorf("probe %s: %d events without a quiet window", probe, realtimeEventBudget)
}

// awaitUntil is await bounded by timer and drained; timedOut reports that one of
// them fired before a matching event. A nil channel never fires.
func (e *realtimeEvents) awaitUntil(probe RealtimeProbe, timer <-chan time.Time, drained <-chan struct{}, match func(*genai.RealtimeEvent) bool, abort func(*genai.RealtimeEvent) error) (_ genai.RealtimeEvent, timedOut bool, _ error) {
	var zero genai.RealtimeEvent
	for range realtimeEventBudget {
		p, timedOut := e.pull(timer, drained)
		if timedOut {
			return zero, true, nil
		}
		ev, err, ok := p.ev, p.err, p.ok
		if !ok || errors.Is(err, io.EOF) {
			return zero, false, fmt.Errorf("probe %s: %w", probe, errRealtimeEnded)
		}
		if err != nil {
			return zero, false, fmt.Errorf("probe %s: receive: %w", probe, err)
		}
		if err := ev.Content.Validate(); err != nil {
			return zero, false, fmt.Errorf("probe %s: invalid %s content: %w", probe, ev.Kind, err)
		}
		e.report.OutputAudio = e.report.OutputAudio || e.outputAudio(&ev)
		switch ev.Kind {
		case genai.RealtimeEventContentAudio:
			e.audio = e.audio || len(ev.Content.Audio) != 0
		case genai.RealtimeEventTranscriptOutput:
			e.outputTranscript = e.outputTranscript || ev.Content.Text != ""
		case genai.RealtimeEventContentText:
			e.report.OutputText = e.report.OutputText || ev.Content.Text != ""
		case genai.RealtimeEventContentReasoning:
			e.report.Reasoning = e.report.Reasoning || ev.Content.Reasoning != ""
		case genai.RealtimeEventUsage:
			e.addUsage(&ev)
		case genai.RealtimeEventTranscriptInput:
			e.inputFinal = e.inputFinal || ev.Content.Final
			if ev.Content.Text != "" {
				if e.requested {
					e.report.InputTranscriptRequested = true
				} else {
					e.report.InputTranscriptUnrequested = true
				}
			}
			if ev.Usage != nil {
				e.report.InputTranscriptUsage = true
				e.addUsage(&ev)
			}
		default:
		}
		if ev.Kind == genai.RealtimeEventError {
			return zero, false, fmt.Errorf("probe %s: provider error: %w", probe, realtimeEventError(ev.Error))
		}
		if abort != nil {
			if err := abort(&ev); err != nil {
				return zero, false, fmt.Errorf("probe %s: %w", probe, err)
			}
		}
		if match(&ev) {
			return ev, false, nil
		}
	}
	return zero, false, fmt.Errorf("probe %s: %d events without a matching event", probe, realtimeEventBudget)
}

// generating reports that the response produced non-empty output. A duplex
// session's audio is none: GPT-Live streams it continuously, silence included,
// and a recording masks the samples that would tell them apart, so its text
// and output transcript mark output instead.
func (e *realtimeEvents) generating(ev *genai.RealtimeEvent) bool {
	switch ev.Kind {
	case genai.RealtimeEventContentAudio:
		return !e.continuous && len(ev.Content.Audio) != 0
	case genai.RealtimeEventTranscriptOutput, genai.RealtimeEventContentText:
		return ev.Content.Text != ""
	default:
		return false
	}
}

// outputAudio reports that ev shows the model speaking: nonempty audio that
// [realtimeEvents.generating] counts as output, or, in a duplex session whose
// audio carries no such signal, an output transcript of audio already
// streaming.
func (e *realtimeEvents) outputAudio(ev *genai.RealtimeEvent) bool {
	if ev.Kind == genai.RealtimeEventContentAudio {
		return e.generating(ev)
	}
	return e.continuous && e.audio && ev.Kind == genai.RealtimeEventTranscriptOutput && e.generating(ev)
}

// addUsage accumulates one non-cumulative snapshot. A duplicate response ID
// does not affect the total. Rate limits replace the previous snapshot.
func (e *realtimeEvents) addUsage(ev *genai.RealtimeEvent) {
	if ev.Usage == nil {
		return
	}
	if ev.ResponseID != "" {
		if _, ok := e.usageIDs[ev.ResponseID]; ok {
			return
		}
		e.usageIDs[ev.ResponseID] = struct{}{}
	}
	e.report.Usage.Add(ev.Usage)
	if ev.Usage.ReasoningTokens != 0 {
		e.report.Reasoning = true
	}
	if e.report.Usage.ServiceTier == "" {
		e.report.Usage.ServiceTier = ev.Usage.ServiceTier
	}
	if len(ev.Usage.Limits) != 0 {
		e.report.Usage.Limits = slices.Clone(ev.Usage.Limits)
	}
}

// realtimeAbort returns an abort predicate that rejects the event kinds that end
// a wait early with reason.
func realtimeAbort(reason string, kinds ...genai.RealtimeEventKind) func(*genai.RealtimeEvent) error {
	return func(e *genai.RealtimeEvent) error {
		if slices.Contains(kinds, e.Kind) {
			return errors.New(reason)
		}
		return nil
	}
}

// realtimeEventError returns a non-nil error for an Error event.
func realtimeEventError(e *genai.RealtimeError) error {
	if e == nil {
		return errors.New("event carried no detail")
	}
	return e
}

// realtimeTurnDone reports a completed provider turn.
func realtimeTurnDone(e *genai.RealtimeEvent) bool {
	return e.Kind == genai.RealtimeEventTurnDone
}

// realtimeToolCalls reports complete tool calls.
func realtimeToolCalls(e *genai.RealtimeEvent) bool {
	return e.Kind == genai.RealtimeEventContentToolCalls
}

// realtimeInterrupted reports that the provider stopped generating.
func realtimeInterrupted(e *genai.RealtimeEvent) bool {
	return e.Kind == genai.RealtimeEventInterrupted
}
