// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// provider base: ProviderBase JSON HTTP requests, API errors, NotImplemented stubs, time and duration JSON types

// Package base provides shared infrastructure for implementing genai providers.
//
// It is not meant to be used by end users.
package base

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"iter"
	"math"
	"net/http"
	"os"
	"reflect"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
	"unsafe"

	"github.com/maruel/httpjson"
	"github.com/maruel/roundtrippers"

	"github.com/maruel/genai"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/bb"
	"github.com/maruel/genai/internal/sse"
)

// Unknown preserves JSON for a provider field whose structure is not yet implemented.
//
// When [internal.BeLenient] is false, decoding panics unless the value is null or
// an empty object. This makes populated placeholder fields visible in tests.
// JSON null resets the value to nil without allocating.
// Fields that intentionally accept arbitrary JSON should use [jsontext.Value] instead.
type Unknown jsontext.Value

// MarshalJSON implements [json.Marshaler], preserving the raw JSON value.
func (u Unknown) MarshalJSON() ([]byte, error) {
	return jsontext.Value(u).MarshalJSON()
}

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (u *Unknown) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, readErr := dec.ReadValue()
	if readErr != nil {
		return readErr
	}
	v := bytes.TrimSpace(b)
	if bytes.Equal(v, []byte("null")) {
		*u = nil
		return nil
	}
	if !internal.BeLenient {
		if len(v) < 2 || v[0] != '{' || v[len(v)-1] != '}' || len(bytes.TrimSpace(v[1:len(v)-1])) != 0 {
			panic(fmt.Sprintf("base.Unknown: unimplemented JSON value: %s", b))
		}
	}
	*u = append((*u)[:0], b...)
	return nil
}

// EmbeddingVector decodes numeric arrays or packed float32 JSON strings into vector values.
type EmbeddingVector []float32

// UnmarshalJSONFrom decodes a vector without changing its numeric values.
//
//nolint:gosec // The view stays within checked, aligned storage and retains the backing allocation.
func (v *EmbeddingVector) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	*v = nil
	var out []float32
	if dec.PeekKind() == jsontext.KindBeginArray {
		if err := json.UnmarshalDecode(dec, &out); err != nil {
			return err
		}
	} else {
		var data []byte
		if err := json.UnmarshalDecode(dec, &data); err != nil {
			return err
		}
		if len(data) == 0 || len(data)%4 != 0 {
			return fmt.Errorf("embedding byte length must be a nonzero multiple of four, got %d", len(data))
		}
		p := unsafe.Pointer(unsafe.SliceData(data))
		if binary.NativeEndian.Uint16([]byte{1, 0}) == 1 && uintptr(p)%unsafe.Alignof(float32(0)) == 0 {
			out = unsafe.Slice((*float32)(p), len(data)/4)
		} else {
			out = make([]float32, len(data)/4)
			for i := range out {
				out[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:]))
			}
		}
	}
	if len(out) == 0 {
		return errors.New("embedding vector is empty")
	}
	*v = out
	return nil
}

// DefaultTransport integrates HTTP retries.
//
// It uses a quite long retry count. If latency matters for you, you may want to use a shorter retry policy.
// Do this by passing the `wrapper` argument in the `New()` function and ignore the `http.RoundTripper` passed
// in.
var DefaultTransport http.RoundTripper = &roundtrippers.Retry{
	Transport: http.DefaultTransport,
	Policy: &roundtrippers.ExponentialBackoff{
		MaxTryCount: 10,
		MaxDuration: 60 * time.Second,
		Exp:         1.5,
	},
}

// CheckDuplicateGenOptions returns an error if the same GenOption concrete type appears more than once.
func CheckDuplicateGenOptions(opts []genai.GenOption) error {
	seen := map[reflect.Type]struct{}{}
	for _, opt := range opts {
		t := reflect.TypeOf(opt)
		if _, ok := seen[t]; ok {
			return fmt.Errorf("duplicate option %T", opt)
		}
		seen[t] = struct{}{}
	}
	return nil
}

// CheckDuplicateProviderOptions returns an error if the same ProviderOption concrete type appears more than once.
func CheckDuplicateProviderOptions(opts []genai.ProviderOption) error {
	seen := map[reflect.Type]struct{}{}
	for _, opt := range opts {
		t := reflect.TypeOf(opt)
		if _, ok := seen[t]; ok {
			return fmt.Errorf("duplicate provider option %T", opt)
		}
		seen[t] = struct{}{}
	}
	return nil
}

// ErrAPIKeyRequired is returned by the providers New() function when no key was found.
//
//nolint:errname // Preserve the exported API and provider wire type name.
type ErrAPIKeyRequired struct {
	EnvVar string
	URL    string
}

func (e *ErrAPIKeyRequired) Error() string {
	if e.URL != "" {
		return fmt.Sprintf("api key is required; set environment variable %s to it, and get a key at %s", e.EnvVar, e.URL)
	}
	return fmt.Sprintf("api key is required; set environment variable %s to it", e.EnvVar)
}

// ErrAPI is returned when the API returns a structured error.
type ErrAPI interface {
	error
	IsAPIError() bool
}

// ErrNotSupported is returned when a method or option is not implemented because the provider doesn't support
// it.
//
// Options names each rejected option, input or argument by its Go identifier without the package: a type
// ("GenOptionSeed", "RealtimeCancel") or a type and field ("GenOptionText.Seed",
// "RealtimeOptionAudio.InputLanguage", "RealtimeInputContent.Commit"). A provider's own types use the same form
// ("RealtimeOption.MaxOutputTokens"); a method argument is the method and parameter ("Transcribe.language").
// Options is empty when the provider, model or server lacks the whole capability.
//
//nolint:errname // Preserve the exported API and provider wire type name.
type ErrNotSupported struct {
	Options []string
}

func (e *ErrNotSupported) Error() string {
	if len(e.Options) == 0 {
		return "not supported"
	}
	return "not supported: " + strings.Join(e.Options, ", ")
}

// NotImplemented implements remote [genai.Provider] methods, all returning [ErrNotSupported].
type NotImplemented struct{}

// ConnectRealtime implements [genai.Provider].
func (*NotImplemented) ConnectRealtime(context.Context, ...genai.RealtimeOption) (genai.RealtimeSession, error) {
	return nil, &ErrNotSupported{}
}

// PrepareRealtimePeer implements [genai.Provider].
func (*NotImplemented) PrepareRealtimePeer(context.Context, ...genai.RealtimeOption) (genai.RealtimePeer, error) {
	return nil, &ErrNotSupported{}
}

// Embed implements [genai.Provider].
func (*NotImplemented) Embed(context.Context, *genai.EmbeddingRequest) (*genai.EmbeddingResponse, error) {
	return nil, &ErrNotSupported{}
}

// SystemOne implements [genai.Provider].
func (*NotImplemented) SystemOne(context.Context, *genai.SystemOneRequest) (*genai.SystemOneResponse, error) {
	return nil, &ErrNotSupported{}
}

// GenSync implements [genai.Provider].
func (*NotImplemented) GenSync(context.Context, genai.Messages, ...genai.GenOption) (genai.Result, error) {
	return genai.Result{}, &ErrNotSupported{}
}

// GenStream implements [genai.Provider].
func (*NotImplemented) GenStream(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (replies iter.Seq[genai.Reply], finish func() (genai.Result, error)) {
	return yieldNothing[genai.Reply], func() (genai.Result, error) {
		return genai.Result{}, &ErrNotSupported{}
	}
}

// ListModels implements [genai.Provider].
func (*NotImplemented) ListModels(context.Context) ([]genai.Model, error) {
	return nil, &ErrNotSupported{}
}

// GenAsync implements [genai.Provider].
func (*NotImplemented) GenAsync(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (genai.Job, error) {
	return "", &ErrNotSupported{}
}

// PokeResult implements [genai.Provider].
func (*NotImplemented) PokeResult(ctx context.Context, job genai.Job) (genai.Result, error) {
	return genai.Result{}, &ErrNotSupported{}
}

// CacheAddRequest implements [genai.Provider].
func (*NotImplemented) CacheAddRequest(ctx context.Context, msgs genai.Messages, name, displayName string, ttl time.Duration, opts ...genai.GenOption) (string, error) {
	return "", &ErrNotSupported{}
}

// CacheList implements [genai.Provider].
func (*NotImplemented) CacheList(ctx context.Context) ([]genai.CacheEntry, error) {
	return nil, &ErrNotSupported{}
}

// CacheDelete implements [genai.Provider].
func (*NotImplemented) CacheDelete(ctx context.Context, name string) error {
	return &ErrNotSupported{}
}

// Capabilities implements [genai.Provider].
func (*NotImplemented) Capabilities() genai.ProviderCapabilities {
	return genai.ProviderCapabilities{}
}

// ProviderBase implements the base functionality to help implementing a base.Provider.
//
// It contains the shared HTTP client functionality used across all API clients.
type ProviderBase[PErrorResponse ErrAPI] struct {
	// Client is exported for testing replay purposes.
	Client http.Client
	// Lenient allows unknown fields in the response.
	//
	// Use this in production so that your client doesn't break when the server
	// add new fields.
	Lenient bool
	// APIKeyURL is the URL to present to the user upon authentication error.
	APIKeyURL string
	// Model is the default model used for chat requests
	Model string
	// OutputModalities is the output modalities supported by the provider.
	OutputModalities genai.Modalities
	// ModelOptional is true if a model name is not required to use the provider.
	ModelOptional bool

	// mu protects errorResponse and lastResp.
	mu sync.Mutex
	// errorResponse is the reflected type of PErrorResponse, lazily initialized by lateInit.
	errorResponse reflect.Type
	// lastResp stores the HTTP headers from the most recent response for rate limit extraction.
	lastResp http.Header
}

// JSONRequest simplifies doing an HTTP PATCH/DELETE/PUT in JSON.
//
// In is optional.
//
// As with [http.Client.Do], the caller owns the response body only on success.
// Buffers post data in memory.
func (c *ProviderBase[PErrorResponse]) JSONRequest(ctx context.Context, method, url string, in any) (*http.Response, error) {
	var b io.Reader
	if in != nil {
		data, err := json.Marshal(in, internal.JSONMarshalOptions)
		if err != nil {
			return nil, fmt.Errorf("internal error: %w", err)
		}
		b = bytes.NewReader(append(data, '\n'))
	}
	req, err := http.NewRequestWithContext(ctx, method, url, b)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json; charset=utf-8")
	resp, err := c.Client.Do(req)
	// This is a good place to debug if there's an HTTP recording problem.
	return resp, err
}

// Validate checks that the provider is properly configured.
func (c *ProviderBase[PErrorResponse]) Validate() error {
	if !c.ModelOptional && c.Model == "" {
		return errors.New("a model is required")
	}
	return nil
}

// LastResponseHeaders returns the HTTP headers of the last response.
func (c *ProviderBase[PErrorResponse]) LastResponseHeaders() http.Header {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.lastResp
}

// DoRequest performs an HTTP request and handles error responses.
//
// It takes care of sending the request, decoding the response, and handling errors.
// All API clients should use this method for their HTTP communication needs.
func (c *ProviderBase[PErrorResponse]) DoRequest(ctx context.Context, method, url string, in, out any) error {
	resp, err := c.JSONRequest(ctx, method, url, in) //nolint:bodyclose // DecodeResponse closes the body.
	if err != nil {
		return err
	}
	return c.DecodeResponse(resp, url, out)
}

// DecodeResponse decodes an HTTP response into the output struct.
func (c *ProviderBase[PErrorResponse]) DecodeResponse(resp *http.Response, url string, out any) error {
	c.lateInit()
	c.mu.Lock()
	c.lastResp = resp.Header
	c.mu.Unlock()
	if resp.StatusCode != http.StatusOK {
		return c.DecodeError(url, resp)
	}
	b, err := io.ReadAll(resp.Body)
	if err2 := resp.Body.Close(); err == nil {
		err = err2
	}
	if err != nil {
		return err
	}
	// It's an HTTP 200, it generally should be a success.
	opts := json.RejectUnknownMembers(!c.Lenient)
	errJSON := internal.DecodeJSON(b, out, opts)
	v := reflect.ValueOf(out)
	if errJSON == nil && v.Kind() == reflect.Pointer && !v.IsNil() && !v.Elem().IsZero() {
		return nil
	}
	er := reflect.New(c.errorResponse).Interface().(PErrorResponse) //nolint:forcetypeassert // The reflected type comes from the corresponding generic parameter.
	errAPI := internal.DecodeJSON(b, er, opts)
	if errAPI == nil && !reflect.ValueOf(er).Elem().IsZero() {
		return er
	}
	if errJSON != nil {
		return &internal.BadError{Err: errJSON}
	}
	return nil
}

// DecodeError handles HTTP error responses from API calls.
//
// It handles JSON decoding of error responses and provides appropriate error messages
// with context such as API key URLs for unauthorized errors. Error bodies are limited
// to 1 MiB; oversized bodies retain their HTTP status and bounded diagnostic prefix.
// The [httpjson.Error] it joins carries the response headers, such as Retry-After.
func (c *ProviderBase[PErrorResponse]) DecodeError(url string, resp *http.Response) error {
	c.mu.Lock()
	c.lastResp = resp.Header
	c.mu.Unlock()
	c.lateInit()
	const maxErrorBody = 1024 * 1024
	b, err := io.ReadAll(io.LimitReader(resp.Body, maxErrorBody+1))
	if err2 := resp.Body.Close(); err == nil {
		err = err2
	}
	if err != nil {
		return err
	}
	if len(b) > maxErrorBody {
		return errors.Join(&httpjson.Error{StatusCode: resp.StatusCode, Header: resp.Header, ResponseBody: b[:maxErrorBody]}, errors.New("HTTP error response exceeds 1 MiB"))
	}
	var errs []error
	herr := &httpjson.Error{StatusCode: resp.StatusCode, Header: resp.Header, ResponseBody: b}
	er := reflect.New(c.errorResponse).Interface().(PErrorResponse) //nolint:forcetypeassert // The reflected type comes from the corresponding generic parameter.
	if err := internal.DecodeJSON(b, er, json.RejectUnknownMembers(!c.Lenient)); err == nil {
		errs = append(errs, herr)
		// It may have succeeded but not decoded anything.
		if v := reflect.ValueOf(er); !reflect.DeepEqual(v, reflect.Zero(c.errorResponse).Interface()) {
			errs = append(errs, er)
		}
	} else if internal.IsUnknownJSONField(err) {
		// In strict mode, return the decoding error instead.
		errs = append(errs, err)
	} else {
		errs = append(errs, herr)
	}
	if c.APIKeyURL != "" && resp.StatusCode == http.StatusUnauthorized && !strings.Contains(er.Error(), c.APIKeyURL) {
		errs = append(errs, fmt.Errorf("get a new API key at %s", c.APIKeyURL))
	}
	return errors.Join(errs...)
}

func (c *ProviderBase[PErrorResponse]) lateInit() {
	// TODO: Figure out how to not use reflection.
	c.mu.Lock()
	if c.errorResponse == nil {
		var in PErrorResponse
		c.errorResponse = reflect.TypeOf(in).Elem()
	}
	c.mu.Unlock()
}

//

// Obj is a generic interface for chat-related types (both requests and responses).
type Obj interface{ any }

// InitializableRequest is an interface for request types that can be initialized.
type InitializableRequest interface {
	// Init initializes the request with messages, options, and model.
	Init(msgs genai.Messages, model string, opts ...genai.GenOption) error
	// SetStream set the stream mode.
	SetStream(enabled bool)
}

// ResultConverter converts a provider-specific result to a [genai.Result].
type ResultConverter interface {
	ToResult() (genai.Result, error)
}

//

// Provider implements [genai.Provider].
//
// It includes common functionality for clients that provide chat capabilities.
//
// It only accepts text modality.
type Provider[PErrorResponse ErrAPI, PGenRequest InitializableRequest, PGenResponse ResultConverter, GenStreamChunkResponse Obj] struct {
	ProviderBase[PErrorResponse]

	// GenSyncURL is the endpoint URL for chat API requests
	GenSyncURL string
	// GenStreamURL is the endpoint URL for chat stream API requests. It defaults to GenURL if unset.
	GenStreamURL string
	// ProcessStream is the function that processes stream packets created by GenStreamRaw to be used in
	// GenStream.
	ProcessStream func(it iter.Seq[GenStreamChunkResponse]) (iter.Seq[genai.Reply], func() (genai.Usage, [][]genai.Logprob, error))
	// ProcessHeaders is the function that processes HTTP headers to extract rate limit information.
	ProcessHeaders func(http.Header) []genai.RateLimit
	// LieToolCalls lie the FinishReason on tool calls.
	LieToolCalls bool
	// PreloadedModels is a list of preloaded models provided by the user to save on HTTP requests for
	// ListModels.
	PreloadedModels []genai.Model

	// Protected by Base.mu.
	chatRequest  reflect.Type
	chatResponse reflect.Type
}

// GenSync implements [genai.Provider].
func (c *Provider[PErrorResponse, PGenRequest, PGenResponse, GenStreamChunkResponse]) GenSync(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (genai.Result, error) {
	res := genai.Result{}
	c.lateInit()
	if err := CheckDuplicateGenOptions(opts); err != nil {
		return res, err
	}
	in := reflect.New(c.chatRequest).Interface().(PGenRequest) //nolint:forcetypeassert // The reflected type comes from the corresponding generic parameter.
	if err := in.Init(msgs, c.Model, opts...); err != nil {
		return res, err
	}
	out := reflect.New(c.chatResponse).Interface().(PGenResponse) //nolint:forcetypeassert // The reflected type comes from the corresponding generic parameter.
	if err := c.GenSyncRaw(ctx, in, out); err != nil {
		return res, err
	}
	// Capture headers immediately after the HTTP call, before any other work that could allow a concurrent
	// request to overwrite lastResp.
	lastResp := c.LastResponseHeaders()
	res, err := out.ToResult()
	if err != nil {
		return res, err
	}
	if err := res.Validate(); err != nil {
		// Catch provider implementation bugs.
		return res, &internal.BadError{Err: err}
	}
	if !c.Lenient {
		if err := res.Usage.Validate(); err != nil {
			return res, &internal.BadError{Err: err}
		}
	}
	if c.ProcessHeaders != nil && lastResp != nil {
		res.Usage.Limits = c.ProcessHeaders(lastResp)
	}
	return res, nil
}

// GenStream implements [genai.Provider].
func (c *Provider[PErrorResponse, PGenRequest, PGenResponse, GenStreamChunkResponse]) GenStream(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (replies iter.Seq[genai.Reply], finish func() (genai.Result, error)) {
	res := genai.Result{}
	var finalErr error

	fnFragments := func(yield func(genai.Reply) bool) {
		c.lateInit()
		if err := CheckDuplicateGenOptions(opts); err != nil {
			finalErr = err
			return
		}
		in := reflect.New(c.chatRequest).Interface().(PGenRequest) //nolint:forcetypeassert // The reflected type comes from the corresponding generic parameter.
		if err := in.Init(msgs, c.Model, opts...); err != nil {
			finalErr = err
			return
		}
		// Converts raw chunks into fragments.
		// Generate parsed chunks from the raw JSON SSE stream.
		chunks, finish := c.GenStreamRaw(ctx, in)
		// Capture headers immediately after the HTTP call, before iterating. This prevents a concurrent
		// request from overwriting lastResp.
		lastResp := c.LastResponseHeaders()
		fragments, finish2 := c.ProcessStream(chunks)
		sent := false
		for f := range fragments {
			// Instead of having each parser check for empty fragments, check it here. It's slightly less efficient
			// but makes the code easier to write.
			if f.IsZero() {
				continue
			}
			if err := f.Validate(); err != nil {
				// Catch provider implementation bugs.
				finalErr = &internal.BadError{Err: err}
				break
			}
			if err := res.Accumulate(&f); err != nil {
				finalErr = &internal.BadError{Err: err}
				break
			}
			sent = true
			if !yield(f) {
				break
			}
		}
		if err := finish(); finalErr == nil {
			finalErr = err
		}
		var err error
		res.Usage, res.Logprobs, err = finish2()
		if finalErr == nil {
			finalErr = err
		}
		if !sent && finalErr == nil {
			// This happens with some internal failures, like gpt-oss-120b with Stop.
			finalErr = errors.New("model sent no reply")
		}
		if c.ProcessHeaders != nil && lastResp != nil {
			res.Usage.Limits = c.ProcessHeaders(lastResp)
		}
		if c.LieToolCalls && res.Usage.FinishReason == genai.FinishedStop {
			for i := range res.Replies {
				if !res.Replies[i].ToolCall.IsZero() {
					// Lie for the benefit of everyone.
					res.Usage.FinishReason = genai.FinishedToolCalls
					break
				}
			}
		}
	}
	fnFinish := func() (genai.Result, error) {
		if finalErr != nil {
			return res, finalErr
		}
		if err := res.Validate(); err != nil {
			// Catch provider implementation bugs.
			return res, &internal.BadError{Err: err}
		}
		if !c.Lenient {
			if err := res.Usage.Validate(); err != nil {
				return res, &internal.BadError{Err: err}
			}
		}
		return res, nil
	}
	return fnFragments, fnFinish
}

// ValidateUsage checks the token accounting contract of u when
// [internal.BeLenient] is false, for providers without a per-client Lenient
// option. A violation is a provider mapping bug, reported as [internal.BadError].
func ValidateUsage(u *genai.Usage) error {
	if internal.BeLenient {
		return nil
	}
	if err := u.Validate(); err != nil {
		return &internal.BadError{Err: err}
	}
	return nil
}

// GenSyncRaw is the generic raw implementation for the generation API endpoint.
// It sets Stream to false and sends a request to the chat URL.
func (c *Provider[PErrorResponse, PGenRequest, PGenResponse, GenStreamChunkResponse]) GenSyncRaw(ctx context.Context, in PGenRequest, out PGenResponse) error {
	if err := c.Validate(); err != nil {
		return &internal.BadError{Err: err}
	}
	in.SetStream(false)
	return c.DoRequest(ctx, "POST", c.GenSyncURL, in, out)
}

// GenStreamRaw is the generic raw implementation for streaming Gen API endpoints.
// It sets Stream to true, enables stream options if available, and handles the SSE response.
// Breaking iteration closes the response body and stops prefetching.
func (c *Provider[PErrorResponse, PGenRequest, PGenResponse, GenStreamChunkResponse]) GenStreamRaw(ctx context.Context, in PGenRequest) (events iter.Seq[GenStreamChunkResponse], finish func() error) {
	// Normally this shouldn't be needed here but gemini calls this function directly.
	c.lateInit()
	if err := c.Validate(); err != nil {
		return yieldNothing[GenStreamChunkResponse], func() error {
			return &internal.BadError{Err: err}
		}
	}
	in.SetStream(true)
	url := c.GenStreamURL
	if url == "" {
		url = c.GenSyncURL
	}
	ctx, cancel := context.WithCancelCause(ctx)
	resp, err := c.JSONRequest(ctx, "POST", url, in) //nolint:bodyclose // StreamJSON and DecodeError own response bodies.
	if err != nil {
		cancel(nil)
		return yieldNothing[GenStreamChunkResponse], func() error {
			return &internal.BadError{Err: fmt.Errorf("failed to get server response: %w", err)}
		}
	}
	if resp.StatusCode != http.StatusOK {
		// Generally happens when the request is something the server doesn't support, e.g. logprobs.
		err := c.DecodeError(url, resp)
		cancel(nil)
		return yieldNothing[GenStreamChunkResponse], func() error {
			return err
		}
	}
	c.mu.Lock()
	c.lastResp = resp.Header
	c.mu.Unlock()

	er := reflect.New(c.errorResponse).Interface().(PErrorResponse) //nolint:forcetypeassert // The reflected type comes from the corresponding generic parameter.
	return sse.StreamJSON[GenStreamChunkResponse](ctx, cancel, resp.Body, er, c.Lenient)
}

func (c *Provider[PErrorResponse, PGenRequest, PGenResponse, GenStreamChunkResponse]) lateInit() {
	// TODO: Figure out how to not use reflection.
	c.ProviderBase.lateInit()
	c.mu.Lock()
	if c.chatRequest == nil {
		var in PGenRequest
		c.chatRequest = reflect.TypeOf(in).Elem()
		var out PGenResponse
		c.chatResponse = reflect.TypeOf(out).Elem()
	}
	c.mu.Unlock()
}

//

// TimeS is a JSON encoded unix timestamp in seconds.
//
//nolint:recvcheck // JSON marshaling needs value and pointer method sets.
type TimeS float64

// IsZero reports whether the timestamp is absent.
func (t TimeS) IsZero() bool {
	return t == 0
}

// AsTime returns the time rounded to milliseconds as UTC so its string value doesn't depend on the local time zone.
func (t *TimeS) AsTime() time.Time {
	return time.UnixMilli(int64(math.Round(float64(*t) * float64(time.Second/time.Millisecond)))).UTC()
}

// TimeMS is a JSON encoded unix timestamp in milliseconds.
//
//nolint:recvcheck // JSON marshaling needs value and pointer method sets.
type TimeMS float64

// IsZero reports whether the timestamp is absent.
func (t TimeMS) IsZero() bool {
	return t == 0
}

// AsTime returns the time rounded to milliseconds as UTC so its string value doesn't depend on the local time zone.
func (t *TimeMS) AsTime() time.Time {
	return time.UnixMilli(int64(math.Round(float64(*t)))).UTC()
}

// DurationMS is a JSON encoded duration in milliseconds.
type DurationMS float64

// AsDuration returns the duration truncated to nanoseconds.
func (d *DurationMS) AsDuration() time.Duration {
	return time.Duration(float64(*d) * float64(time.Millisecond))
}

// DurationS is a JSON encoded duration in seconds.
type DurationS float64

// AsDuration returns the duration truncated to nanoseconds.
func (d *DurationS) AsDuration() time.Duration {
	return time.Duration(float64(*d) * float64(time.Second))
}

// DurationNS is a JSON encoded duration in nanoseconds.
type DurationNS int64

// AsDuration returns the duration.
func (d *DurationNS) AsDuration() time.Duration {
	return time.Duration(*d)
}

// Uint8 is a uint8 encoded as a JSON number. A []Uint8 is a JSON array of
// numbers, unlike a []uint8 which encoding/json/v2 encodes as base64.
type Uint8 uint8

// Float64 is a float64 that can be unmarshalled from both JSON numbers and strings.
type Float64 float64

// UnmarshalJSONFrom implements [json.UnmarshalerFrom].
func (f *Float64) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	b, readErr := dec.ReadValue()
	if readErr != nil {
		return readErr
	}
	var v float64
	if err := json.Unmarshal(b, &v, dec.Options()); err == nil {
		*f = Float64(v)
		return nil
	}
	var s string
	if err := json.Unmarshal(b, &s, dec.Options()); err != nil {
		return err
	}
	n, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return err
	}
	*f = Float64(n)
	return nil
}

// SimulateStream simulates GenStream for APIs that do not support streaming.
func SimulateStream(ctx context.Context, c genai.Provider, msgs genai.Messages, opts ...genai.GenOption) (replies iter.Seq[genai.Reply], finish func() (genai.Result, error)) {
	res := genai.Result{}
	var finalErr error

	fnFragments := func(yield func(genai.Reply) bool) {
		res, finalErr = c.GenSync(ctx, msgs, opts...)
		if finalErr == nil {
			for i := range res.Replies {
				r := &res.Replies[i]
				// Generally we do not expect any not document fragments but this can happen in the future.
				if r.Text != "" {
					if !yield(genai.Reply{Text: r.Text}) {
						return
					}
				}
				if !r.Doc.IsZero() {
					if url := r.Doc.URL; url != "" {
						if !yield(genai.Reply{Doc: r.Doc}) {
							return
						}
					} else {
						// We need to buffer and convert.
						src, ok := r.Doc.Src.(*bb.BytesBuffer)
						if !ok {
							raw, err := io.ReadAll(r.Doc.Src)
							if err != nil {
								finalErr = err
								return
							}
							src = &bb.BytesBuffer{D: raw}
						}
						if !yield(genai.Reply{Doc: genai.Doc{Filename: r.Doc.Filename, Src: src}}) {
							return
						}
					}
				}
				if !r.Citation.IsZero() {
					if !yield(genai.Reply{Citation: r.Citation}) {
						return
					}
				}
				if r.Reasoning != "" {
					if !yield(genai.Reply{Reasoning: r.Reasoning, Opaque: r.Opaque}) {
						return
					}
				}
				if !r.ToolCall.IsZero() {
					if !yield(genai.Reply{ToolCall: r.ToolCall}) {
						return
					}
				}
			}
		}
	}
	fnFinish := func() (genai.Result, error) {
		return res, finalErr
	}
	return fnFragments, fnFinish
}

// MimeByExt returns the MIME type for an extension, in any case.
//
// Common formats that providers accept have a fixed type, because those of the operating system vary. The others come
// from [mime.TypeByExtension]. The type has no parameter, such as a charset.
func MimeByExt(ext string) string {
	return internal.MimeByExt(ext)
}

// ServerExit applies the [genai.Server] exit rule to a process that exec.Cmd.Wait returned err for. requested reports
// whether Close or the context requested the stop, and stop is the signal the implementation sends for it.
//
// ps is exec.Cmd.ProcessState after Wait. Wait leaves it nil only when waiting for the process failed
// ([os.Process.Wait] returned an error), so there is no exit status to classify and err, that failure, is
// returned as is.
func ServerExit(err error, ps *os.ProcessState, requested bool, stop os.Signal) error {
	if ps == nil {
		return err
	}
	if !requested {
		if err == nil {
			return fmt.Errorf("unexpected exit: %s", ps)
		}
		return err
	}
	if ps.Success() || runtime.GOOS == "windows" {
		return nil
	}
	if ws, ok := ps.Sys().(syscall.WaitStatus); ok && ws.Signaled() && ws.Signal() == stop {
		return nil
	}
	return err
}

func yieldNothing[T any](yield func(T) bool) {
}

// Nullable is an optional JSON value that can also be explicitly null. The
// field is omitted when Set is false. When Set is true and Value is nil, it
// marshals as null.
type Nullable[T any] struct {
	Set   bool
	Value *T
}

// IsZero reports whether the value is absent.
func (n Nullable[T]) IsZero() bool { return !n.Set }

// MarshalJSON emits the value or null.
func (n Nullable[T]) MarshalJSON() ([]byte, error) {
	if n.Value == nil {
		return []byte("null"), nil
	}
	return json.Marshal(n.Value, internal.JSONMarshalOptions)
}
