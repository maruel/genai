// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// MOSS-Live client: full-duplex realtime voice, WebRTC peer, PCM16 sample rates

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
// [Client.PrepareRealtimePeer] serves the same conversation to a WebRTC client,
// which exchanges the audio with MOSS directly while this package controls the
// session and reports what the client played.
//
// Text and request-oriented generation are not supported.
package moss

import (
	"bytes"
	"context"
	_ "embed"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"net/url"
	"os"
	"reflect"
	"strconv"
	"strings"
	"time"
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
	if r, ok := t.(*roundtrippers.Retry); ok {
		c := *r
		c.Policy = &retryPolicy{r.Policy}
		t = &c
	}
	if wrapper != nil {
		t = wrapper(t)
	}
	c := &Client{
		model: model,
		client: http.Client{
			Transport: &apiKeyHeader{roundtrippers.Header{
				Header:    http.Header{"Authorization": {"Bearer " + apiKey}},
				Transport: &roundtrippers.RequestID{Transport: t},
			}},
		},
	}
	return c, err
}

// Close implements [io.Closer]. It currently does nothing.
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
	return genai.ProviderCapabilities{Realtime: true, RealtimePeer: true}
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
	cfg, err := c.realtimeConfig(opts)
	if err != nil {
		return nil, err
	}
	ws, err := realtime.Dial(ctx, cfg.endpoint+"?"+url.Values{"model": {c.model}}.Encode(), &c.client, maxMessageBytes, 0, 0)
	if err != nil {
		return nil, err
	}
	s := &RealtimeSession{conn: ws, ws: ws, sendMu: make(chan struct{}, 1), info: cfg.info(), toolModes: cfg.toolModes}
	if err := s.setup(ctx, cfg); err != nil {
		return nil, errors.Join(err, ws.Close())
	}
	return s, nil
}

// PrepareRealtimePeer implements [genai.Provider]. It makes no request:
// credential errors surface in [RealtimePeer.Plan], and the limit of concurrent
// connections in [RealtimePeer.Answer].
//
// It accepts the options of [Client.ConnectRealtime] except PCM formats, which
// the SDP negotiates instead.
func (c *Client) PrepareRealtimePeer(_ context.Context, opts ...genai.RealtimeOption) (genai.RealtimePeer, error) {
	cfg, err := c.realtimeConfig(opts)
	if err != nil {
		return nil, err
	}
	for _, opt := range opts {
		if o, ok := opt.(*genai.RealtimeOptionAudio); ok && (o.InputFormat != genai.AudioFormat{} || o.OutputFormat != genai.AudioFormat{}) {
			return nil, fmt.Errorf("moss WebRTC peer: the SDP negotiates the audio format: %w", &base.ErrNotSupported{Options: []string{"RealtimeOptionAudio.InputFormat", "RealtimeOptionAudio.OutputFormat"}})
		}
	}
	return newRealtimePeer(c, cfg), nil
}

// realtimeConfig validates the options of a session.
func (c *Client) realtimeConfig(opts []genai.RealtimeOption) (*realtimeConfig, error) {
	if !strings.HasPrefix(c.model, "moss-live-") {
		return nil, fmt.Errorf("moss realtime model %q: %w", c.model, &base.ErrNotSupported{})
	}
	cfg := &realtimeConfig{endpoint: realtimeEndpoint, outputRate: defaultOutputRate}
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
				cfg.endpoint = o.Endpoint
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
	return cfg, nil
}

// postRTC posts in to an RTC endpoint and decodes the response into out,
// unless nil. Its errors never hold a response that succeeded, which has
// credentials.
func (c *Client) postRTC(ctx context.Context, u string, header http.Header, in, out any) (err error) {
	body, err := json.Marshal(in)
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, u, bytes.NewReader(body))
	if err != nil {
		return err
	}
	maps.Copy(req.Header, header)
	req.Header.Set("Content-Type", "application/json")
	resp, err := c.client.Do(req)
	if err != nil {
		return fmt.Errorf("moss WebRTC peer: %w", err)
	}
	defer func() { err = errors.Join(err, resp.Body.Close()) }()
	data, err := io.ReadAll(io.LimitReader(resp.Body, maxRTCResponse))
	if err != nil {
		return fmt.Errorf("moss WebRTC peer: %w", err)
	}
	if resp.StatusCode/100 != 2 {
		e := &RTCError{StatusCode: resp.StatusCode}
		var r RTCErrorResponse
		// A proxy may answer with another format.
		if json.Unmarshal(data, &r) == nil {
			e.Code, e.Message = r.Error.Code, r.Error.Message
		}
		if s, err := strconv.Atoi(resp.Header.Get("Retry-After")); err == nil {
			e.retryAfter = time.Duration(s) * time.Second
		}
		return e
	}
	if out != nil && json.Unmarshal(data, out) != nil {
		return errors.New("moss WebRTC peer: invalid response")
	}
	return nil
}

// retryPolicy does not retry a WebRTC offer above the account's concurrent
// connections: that limit lasts minutes, and the client that waits for the
// answer needs to know.
type retryPolicy struct {
	roundtrippers.RetryPolicy
}

// ShouldRetry implements [roundtrippers.RetryPolicy].
func (p *retryPolicy) ShouldRetry(req *http.Request, start time.Time, try int, err error, resp *http.Response) bool {
	if resp != nil && resp.StatusCode == http.StatusTooManyRequests && strings.HasSuffix(req.URL.Path, rtcOffers) {
		return false
	}
	return p.RetryPolicy.ShouldRetry(req, start, try, err, resp)
}

// apiKeyHeader adds the API key to the requests that carry no credential of
// their own, as those that a WebRTC grant authorizes do.
type apiKeyHeader struct {
	roundtrippers.Header
}

// RoundTrip implements [http.RoundTripper].
func (h *apiKeyHeader) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.Header.Get("Authorization") != "" {
		return h.Transport.RoundTrip(req)
	}
	return h.Header.RoundTrip(req)
}
