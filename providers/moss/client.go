// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Package moss implements a client for MOSI's MOSS-Live full-duplex realtime voice API.
//
// It is described at https://platform.moss.cn/en/docs/models/moss-live/ and
// https://platform.moss.cn/en/docs/reference/moss-live.
//
// # Realtime
//
// [Client.ConnectRealtime] opens a moss-live-1.1 conversation. MOSS-Live listens
// while it speaks and decides on its own when to reply or yield, so turns are
// always detected by the server. Input is mono PCM16LE at 16 kHz; output is mono
// PCM16LE at 24 kHz unless [RealtimeOption] selects 48 or 16 kHz. Input and
// output transcripts are always sent. The server acknowledges playback on the
// caller's behalf at realtime speed.
//
// Text and request-oriented generation are not supported.
package moss

import (
	"context"
	_ "embed"
	"encoding/json/v2"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"reflect"
	"strings"
	"unicode/utf8"

	"github.com/maruel/roundtrippers"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/realtime"
	"github.com/maruel/genai/scoreboard"
)

//go:embed scoreboard.json
var scoreboardJSON []byte

// Scoreboard for MOSS.
func Scoreboard() scoreboard.Score {
	var s scoreboard.Score
	if err := json.Unmarshal(scoreboardJSON, &s, json.RejectUnknownMembers(true)); err != nil {
		panic(fmt.Errorf("failed to unmarshal scoreboard.json: %w", err))
	}
	return s
}

// realtimeModel is the stable MOSS-Live model ID. moss-live-1.0 maps to it.
const realtimeModel = "moss-live-1.1"

// Client implements [genai.Provider].
type Client struct {
	base.NotImplemented

	client http.Client
	model  string
}

// New creates a new client to talk to the MOSS API.
//
// If ProviderOptionAPIKey is not provided, it tries to load it from the MOSS_API_KEY environment
// variable. If not found, it will still return a client coupled with a [base.ErrAPIKeyRequired]
// error. Get your API key at https://platform.moss.cn/
//
// ProviderOptionModel accepts a MOSS-Live model ID, e.g. "moss-live-1.1" or the snapshot
// "moss-live-1.1-2026-12-03". ModelCheap, ModelGood and ModelSOTA all resolve to "moss-live-1.1",
// MOSS serving a single realtime model.
//
// [RealtimeOption.Endpoint] replaces the realtime WebSocket URL.
func New(ctx context.Context, opts ...genai.ProviderOption) (*Client, error) {
	var apiKey, model string
	var wrapper func(http.RoundTripper) http.RoundTripper
	if err := base.CheckDuplicateProviderOptions(opts); err != nil {
		return nil, err
	}
	for _, opt := range opts {
		if err := opt.Validate(); err != nil {
			return nil, err
		}
		switch v := opt.(type) {
		case genai.ProviderOptionAPIKey:
			apiKey = string(v)
		case genai.ProviderOptionModel:
			model = string(v)
		case genai.ProviderOptionModalities:
			if mod := genai.Modalities(v); len(mod) != 0 && (len(mod) != 1 || mod[0] != genai.ModalityAudio) {
				return nil, fmt.Errorf("unexpected option Modalities %s, only audio is supported", mod)
			}
		case genai.ProviderOptionBare:
			// No agent harness to strip.
		case genai.ProviderOptionTransportWrapper:
			wrapper = v
		default:
			return nil, fmt.Errorf("unsupported option type %T", opt)
		}
	}
	switch model {
	case string(genai.ModelCheap), string(genai.ModelGood), string(genai.ModelSOTA):
		model = realtimeModel
	}
	var err error
	if apiKey == "" {
		if apiKey = os.Getenv("MOSS_API_KEY"); apiKey == "" {
			err = &base.ErrAPIKeyRequired{EnvVar: "MOSS_API_KEY", URL: "https://platform.moss.cn/"}
		}
	}
	t := base.DefaultTransport
	if wrapper != nil {
		t = wrapper(t)
	}
	c := &Client{
		model: model,
		client: http.Client{
			Transport: &roundtrippers.Header{
				Header:    http.Header{"Authorization": {"Bearer " + apiKey}},
				Transport: &roundtrippers.RequestID{Transport: t},
			},
		},
	}
	return c, err
}

// Close implements io.Closer. It currently does nothing.
func (c *Client) Close() error {
	return nil
}

// Name implements [genai.Provider].
func (c *Client) Name() string {
	return "moss"
}

// ModelID implements [genai.Provider].
func (c *Client) ModelID() string {
	return c.model
}

// OutputModalities implements [genai.Provider].
func (c *Client) OutputModalities() genai.Modalities {
	return genai.Modalities{genai.ModalityAudio}
}

// Scoreboard implements [genai.Provider].
func (c *Client) Scoreboard() scoreboard.Score {
	return Scoreboard()
}

// HTTPClient returns the HTTP client to make requests with.
func (c *Client) HTTPClient() *http.Client {
	return &c.client
}

// Capabilities implements [genai.Provider].
func (c *Client) Capabilities() genai.ProviderCapabilities {
	return genai.ProviderCapabilities{Realtime: true}
}

// ConnectRealtime opens a MOSS-Live conversation and waits until the server
// accepted every setting.
//
// It accepts [genai.RealtimeOptionInstructions], [genai.RealtimeOptionTools],
// [genai.RealtimeTurnServer], [genai.Modalities] with audio only,
// [genai.RealtimeOptionAudio] with a voice ID from MOSS's voice list, a 16 kHz
// input format and an OutputLanguage, [genai.IncludeReasoning], which returns
// no reasoning, and [RealtimeOption]. OutputLanguage sets reply_language to its
// primary language, which must be one of the [ReplyLanguage] values; it pins
// the reply language. MOSS-Live has no input language setting.
//
// Sessions accept audio, user text, tool results, cancellation and updates of
// instructions and tools. A text or context message with Generate asks for a
// reply through a fixed instruction, since MOSS-Live has no plain reply
// request. Connections end after 60 minutes; [SessionClosing] warns first.
//
// A [genai.RealtimeTool.Async] tool is declared async_query with
// [genai.RealtimeTool.ReadOnly] and async_effect without it: the model says the
// task is under way and its turn ends before the result; the result starts a
// new run. Any other tool is sync, and ReadOnly marks it read_only.
// response.function_call.cancel_requested becomes
// [genai.RealtimeEventToolCallsCancelled]; a result for a cancelled call fails
// with [genai.RealtimeToolCallCancelledError] instead of the server's
// invalid_tool_result.
//
// The session is a [*RealtimeSession]. Type assert the interface result to call
// [RealtimeSession.SendRaw].
// See https://platform.moss.cn/en/docs/reference/moss-live.
func (c *Client) ConnectRealtime(ctx context.Context, opts ...genai.RealtimeOption) (genai.RealtimeSession, error) {
	if !strings.HasPrefix(c.model, "moss-live-") {
		return nil, fmt.Errorf("moss realtime model %q: %w", c.model, &base.ErrNotSupported{})
	}
	cfg := realtimeConfig{outputRate: defaultOutputRate}
	endpoint := realtimeEndpoint
	seen := make(map[reflect.Type]struct{}, len(opts))
	for _, opt := range opts {
		if opt == nil || (reflect.ValueOf(opt).Kind() == reflect.Pointer && reflect.ValueOf(opt).IsNil()) {
			return nil, errors.New("realtime option must not be nil")
		}
		t := reflect.TypeOf(opt)
		if _, ok := seen[t]; ok {
			return nil, fmt.Errorf("duplicate realtime option type %s", t)
		}
		seen[t] = struct{}{}
		if err := opt.Validate(); err != nil {
			return nil, err
		}
		switch o := opt.(type) {
		case *RealtimeOption:
			if o.Endpoint != "" {
				endpoint = o.Endpoint
			}
		case genai.RealtimeOptionInstructions:
			s := string(o)
			if utf8.RuneCountInString(s) > maxInstructions {
				return nil, fmt.Errorf("moss realtime instructions exceed %d characters", maxInstructions)
			}
			cfg.instructions = &s
		case genai.RealtimeTurnDetection:
			if o == genai.RealtimeTurnManual {
				return nil, fmt.Errorf("moss realtime detects turns on the server: %w", &base.ErrNotSupported{Options: []string{"RealtimeTurnDetection"}})
			}
		case genai.Modalities:
			if len(o) != 0 && (len(o) != 1 || o[0] != genai.ModalityAudio) {
				return nil, fmt.Errorf("moss realtime always speaks: %w", &base.ErrNotSupported{Options: []string{"Modalities"}})
			}
		case *genai.RealtimeOptionAudio:
			if o.InputFormat.SampleRate != 0 && o.InputFormat.SampleRate != realtimeInputRate {
				return nil, fmt.Errorf("moss realtime input is PCM16 at %d Hz: %w", realtimeInputRate, &base.ErrNotSupported{Options: []string{"RealtimeOptionAudio.InputFormat"}})
			}
			// media.configure output_audio.sample_rate accepts 16000, 24000 and 48000:
			// https://platform.moss.cn/en/docs/reference/moss-live
			switch r := o.OutputFormat.SampleRate; r {
			case 0:
			case 16000, 24000, 48000:
				cfg.outputRate = r
			default:
				return nil, fmt.Errorf("moss realtime output is PCM16 at 16000, 24000 or 48000 Hz: %w", &base.ErrNotSupported{Options: []string{"RealtimeOptionAudio.OutputFormat"}})
			}
			if o.InputLanguage != "" {
				return nil, fmt.Errorf("moss realtime has no input language setting: %w", &base.ErrNotSupported{Options: []string{"RealtimeOptionAudio.InputLanguage"}})
			}
			if o.OutputLanguage != "" {
				p, err := realtime.PrimaryLanguage("moss", "RealtimeOptionAudio.OutputLanguage", o.OutputLanguage)
				if err != nil {
					return nil, err
				}
				l := ReplyLanguage(p)
				if err := l.Validate(); err != nil {
					return nil, fmt.Errorf("moss realtime: %w: %w", err, &base.ErrNotSupported{Options: []string{"RealtimeOptionAudio.OutputLanguage"}})
				}
				cfg.reply = base.Nullable[ReplyLanguage]{Set: true, Value: &l}
			}
			// Both transcripts are always sent, whatever the transcription fields request.
			cfg.voice = o.Voice
		case *genai.RealtimeOptionTools:
			tools, err := toTools(o.Tools)
			if err != nil {
				return nil, err
			}
			cfg.tools = &tools
			cfg.toolModes = toolModes(tools)
		case genai.ReasoningOutput:
			// The session decodes no reasoning event, and IncludeReasoning
			// only requests reasoning where available.
		default:
			return nil, fmt.Errorf("moss realtime: %w", &base.ErrNotSupported{Options: []string{internal.TypeName(opt)}})
		}
	}
	ws, err := realtime.Dial(ctx, endpoint+"?"+url.Values{"model": {c.model}}.Encode(), &c.client, maxMessageBytes, 0, 0)
	if err != nil {
		return nil, err
	}
	s := &RealtimeSession{
		ws:     ws,
		sendMu: make(chan struct{}, 1),
		info: genai.RealtimeSessionInfo{
			InputFormat:     genai.AudioFormat{SampleRate: realtimeInputRate},
			OutputFormat:    genai.AudioFormat{SampleRate: cfg.outputRate},
			InputModalities: []genai.Modality{genai.ModalityAudio, genai.ModalityText},
			TurnDetection:   genai.RealtimeTurnServer,
			Capabilities: genai.RealtimeCapabilities{
				CancelResponse: true,
				ToolResults:    true,
				TurnEvents:     true,
				Update:         genai.RealtimeUpdateCapabilities{Instructions: true, Tools: true},
			},
		},
	}
	s.toolModes = cfg.toolModes
	if err := s.setup(ctx, &cfg); err != nil {
		return nil, errors.Join(err, ws.Close())
	}
	return s, nil
}
