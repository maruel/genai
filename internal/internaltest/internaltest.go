// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// test helpers: record modes, Records, option injection wrappers, rate-limit retry, logging

// Package internaltest is awesome sauce for unit testing.
package internaltest

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"iter"
	"log/slog"
	"maps"
	"math"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/maruel/httpjson"
	"gopkg.in/dnaeon/go-vcr.v4/pkg/recorder"

	"github.com/maruel/genai"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/myrecorder"
)

// AssertType asserts the type of v and fails the test if it differs.
//
// It calls [testing.T.Fatalf], so call it from the test goroutine only.
// Elsewhere, such as in an HTTP handler or a
// [github.com/maruel/genai/internal/realtimetest.Peer] script, use a comma-ok
// type assertion and report with [testing.T.Error].
func AssertType[T any](t testing.TB, v any) T {
	value, ok := v.(T)
	if !ok {
		t.Fatalf("got type %T, want %T", v, *new(T))
	}
	return value
}

// RecordMode returns the recording mode the RECORD environment variable
// selects. It fails the test on an unknown value.
func RecordMode(t testing.TB) myrecorder.Mode {
	m, err := envMode()
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// Records manages HTTP recording/playback for tests.
type Records struct {
	Records *myrecorder.Records

	mu       sync.Mutex
	rerecord map[string]struct{} // test names to re-record
}

// NewRecords creates a new Records instance that records according to
// [RecordMode].
func NewRecords() *Records {
	m, err := envMode()
	if err != nil {
		panic(err)
	}
	rr, err := myrecorder.NewRecords("testdata", m)
	if err != nil {
		panic(err)
	}
	if err := rr.Signal("example"); err != nil {
		panic(err.Error())
	}
	return &Records{Records: rr}
}

// Close finalizes all recordings.
//
// In [myrecorder.ModeFailureOnly], it re-runs failed tests to re-record their
// cassettes.
func (r *Records) Close() error {
	filtered := false
	flag.Visit(func(f *flag.Flag) {
		if f.Name == "test.run" || f.Name == "test.skip" {
			filtered = true
		}
	})
	if filtered {
		return nil
	}
	// Collect orphaned recordings before proceeding to rerun.
	// Partial test failures can leave cassettes un-recorded during this run,
	// making them appear orphaned. The rerun with RECORD=all will re-record
	// everything, fixing them.
	orphanedErr := r.Records.Close()
	r.mu.Lock()
	tests := slices.Sorted(maps.Keys(r.rerecord))
	r.mu.Unlock()
	if len(tests) == 0 {
		return orphanedErr
	}
	if err := r.rerun(tests); err != nil {
		return err
	}
	// Re-scan after rerun to detect any truly orphaned cassettes.
	rr, err := myrecorder.NewRecords("testdata", r.Records.Mode)
	if err != nil {
		return err
	}
	if err := rr.Signal("example"); err != nil {
		return err
	}
	return rr.Close()
}

// Record records and replays HTTP requests for unit testing.
//
// The [myrecorder.Records.Mode] controls recording behavior:
//   - [myrecorder.ModeAll]: forcibly re-record all cassettes into
//     testdata/<testname>.yaml.
//   - [myrecorder.ModeFailureOnly]: replay existing interactions; missing ones
//     are recorded as new episodes. If the test fails for any other reason,
//     the cassette is deleted and re-recorded via rerun.
//
// It ignores the port number in the URL both for recording and playback so it
// works with local services like ollama and llama-server.
func (r *Records) Record(t testing.TB, h http.RoundTripper, opts ...recorder.Option) *myrecorder.Recorder {
	return r.RecordWithName(t, t.Name(), h, opts...)
}

// RecordWithName starts a named recording session.
func (r *Records) RecordWithName(t testing.TB, name string, h http.RoundTripper, opts ...recorder.Option) *myrecorder.Recorder {
	rr, err := r.Records.Record(name, h, opts...)
	if err != nil {
		t.Fatal(err)
	}
	// Only delete and re-record on failure when the cassette name matches
	// the test name. Named recordings (e.g. Warmup) are auxiliary — a subtest
	// failure shouldn't cause their deletion.
	isPrimary := t.Name() == name
	t.Cleanup(func() {
		if err := rr.Stop(); err != nil {
			t.Error(err)
		}
		if r.Records.Mode == myrecorder.ModeFailureOnly && t.Failed() && isPrimary {
			_ = os.Remove(rr.CassettePath())
			r.mu.Lock()
			if r.rerecord == nil {
				r.rerecord = make(map[string]struct{})
			}
			r.rerecord[t.Name()] = struct{}{}
			r.mu.Unlock()
		}
	})
	return rr
}

// rerun re-executes the test binary for the given test names with
// [myrecorder.ModeAll], so the (now deleted) cassettes are recorded again.
func (r *Records) rerun(tests []string) error {
	escaped := make([]string, len(tests))
	for i, t := range tests {
		escaped[i] = "^" + regexp.QuoteMeta(t) + "$"
	}
	pattern := strings.Join(escaped, "|")
	cmd := exec.Command(os.Args[0], "-test.run", pattern, "-test.count=1") //nolint:gosec,noctx // Rerun the test binary to completion during cleanup.
	for _, e := range os.Environ() {
		if !strings.HasPrefix(e, "RECORD=") {
			cmd.Env = append(cmd.Env, e)
		}
	}
	// Set RECORD=all so the subprocess starts a real server and records fresh
	// cassettes for the deleted ones.
	cmd.Env = append(cmd.Env, "RECORD="+string(myrecorder.ModeAll))
	fmt.Fprintf(os.Stderr, "Re-recording %d failed test(s)...\n", len(tests))
	out, err := cmd.CombinedOutput()
	if err != nil {
		fmt.Fprintf(os.Stderr, "%s\n", out)
		return fmt.Errorf("re-recording failed: %w", err)
	}
	fmt.Fprintf(os.Stderr, "Re-recorded successfully.\n")
	return nil
}

// ValidateWordResponse validates that the response contains exactly one of the expected words.
func ValidateWordResponse(t testing.TB, resp *genai.Result, want ...string) {
	got := resp.String()
	cleaned := strings.TrimRight(strings.TrimSpace(strings.ToLower(got)), ".!")
	if !slices.Contains(want, cleaned) {
		t.Fatalf("Expected %q, got %q", strings.Join(want, ", "), got)
	}
}

//

// Log returns a [slog.Logger] that redirects to [testing.TB.Log] and adds it to the Context.
func Log(tb testing.TB) (context.Context, *slog.Logger) {
	level := &slog.LevelVar{}
	if *superVerbose {
		flag.Visit(func(f *flag.Flag) {
			if f.Name == "test.v" {
				level.Set(slog.LevelDebug)
			}
		})
	}
	l := slog.New(slog.NewTextHandler(&WriterToLog{T: tb}, &slog.HandlerOptions{
		AddSource: true,
		Level:     level,
		ReplaceAttr: func(groups []string, a slog.Attr) slog.Attr {
			switch a.Key {
			case "level":
				a.Key = "l"
				a.Value = slog.StringValue(a.Value.String()[:3])
			case "source":
				a.Key = "s"
				s := a.Value.Any().(*slog.Source) //nolint:forcetypeassert // The value was constructed by this test helper.
				s.File = filepath.Base(s.File)
			case "time":
				a = slog.Attr{}
			}
			return a
		},
	}))
	ctx := internal.WithLogger(tb.Context(), l)
	return ctx, l
}

// LogFile returns a file to be used as log that is only saved when the test fails.
//
// This makes it possible to inspect the logs for debugging, yet keeps the test cacheable by "go test".
func LogFile(tb testing.TB, cache, name string) *os.File {
	p := filepath.Join(tb.TempDir(), name)
	l, err := os.Create(p) //nolint:gosec // Recording under the package testdata.
	if err != nil {
		tb.Fatal(err)
	}
	tb.Cleanup(func() {
		if err2 := l.Close(); err2 != nil {
			tb.Error(err2)
		}
		if tb.Failed() {
			dst := filepath.Join(cache, name)
			if err2 := os.Rename(p, dst); err2 != nil {
				// Fallback for cross-device rename (Windows "different disk drive"). Copy then delete.
				srcF, err3 := os.Open(p) //nolint:gosec // Recording under the package testdata.
				if err3 != nil {
					tb.Error(err2)
				} else {
					defer func() { _ = srcF.Close() }()
					if err4 := os.MkdirAll(filepath.Dir(dst), 0o750); err4 != nil {
						tb.Error(err4)
					} else {
						dstF, err5 := os.Create(dst) //nolint:gosec // Recording under the package testdata.
						if err5 != nil {
							tb.Error(err5)
						} else {
							if _, err6 := io.Copy(dstF, srcF); err6 != nil {
								_ = dstF.Close()
								tb.Error(err6)
							} else if err7 := dstF.Close(); err7 != nil {
								tb.Error(err7)
							} else if err8 := os.Remove(p); err8 != nil {
								tb.Error(err8)
							}
						}
					}
				}
			}
		}
	})
	return l
}

// InjectOptions injects options into the provider GenSync and GenStream calls.
//
// Injected options are merged into the caller's options: an injected option of a type the caller already
// provided only fills the fields the caller left unset, so a provider never receives the same GenOption type
// twice. Injected options of a type the caller did not provide are appended.
//
// When Skip is set, it is called with the caller's options and injection is disabled for the call when it
// returns true. This is used to preserve a caller's explicit request, for example keeping web search enabled
// when a provider toggles it off by default.
type InjectOptions struct {
	genai.Provider

	Opts []genai.GenOption
	Skip func(opts []genai.GenOption) bool
}

// GenSync implements [genai.Provider].
func (i *InjectOptions) GenSync(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (genai.Result, error) {
	return i.Provider.GenSync(ctx, msgs, i.inject(opts)...)
}

// GenStream implements [genai.Provider].
func (i *InjectOptions) GenStream(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (replies iter.Seq[genai.Reply], finish func() (genai.Result, error)) {
	return i.Provider.GenStream(ctx, msgs, i.inject(opts)...)
}

// Unwrap returns the wrapped provider.
func (i *InjectOptions) Unwrap() genai.Provider {
	return i.Provider
}

func (i *InjectOptions) inject(opts []genai.GenOption) []genai.GenOption {
	if i.Skip != nil && i.Skip(opts) {
		return opts
	}
	return mergeGenOptions(opts, i.Opts)
}

// InjectRealtimeOptions appends options to the provider ConnectRealtime calls.
//
// The caller's options are kept first. The provider rejects a duplicate option
// type, so a caller must not pass an option type that Opts also contains.
type InjectRealtimeOptions struct {
	genai.Provider

	Opts []genai.RealtimeOption
}

// ConnectRealtime implements [genai.Provider].
func (i *InjectRealtimeOptions) ConnectRealtime(ctx context.Context, opts ...genai.RealtimeOption) (genai.RealtimeSession, error) {
	injected := make([]genai.RealtimeOption, 0, len(opts)+len(i.Opts))
	injected = append(injected, opts...)
	injected = append(injected, i.Opts...)
	return i.Provider.ConnectRealtime(ctx, injected...)
}

// Unwrap returns the wrapped provider.
func (i *InjectRealtimeOptions) Unwrap() genai.Provider {
	return i.Provider
}

// InjectInputTranscriptionOptions appends Opts to a ConnectRealtime call that
// requests [genai.RealtimeOptionAudio.InputTranscription], for a provider that
// needs a provider option with it, such as OpenAI's transcription model.
type InjectInputTranscriptionOptions struct {
	genai.Provider

	Opts []genai.RealtimeOption
}

// ConnectRealtime implements [genai.Provider].
func (i *InjectInputTranscriptionOptions) ConnectRealtime(ctx context.Context, opts ...genai.RealtimeOption) (genai.RealtimeSession, error) {
	for _, opt := range opts {
		if a, ok := opt.(*genai.RealtimeOptionAudio); ok && a.InputTranscription {
			return i.Provider.ConnectRealtime(ctx, slices.Concat(opts, i.Opts)...)
		}
	}
	return i.Provider.ConnectRealtime(ctx, opts...)
}

// Unwrap returns the wrapped provider.
func (i *InjectInputTranscriptionOptions) Unwrap() genai.Provider {
	return i.Provider
}

// RetryOnRateLimit wraps a provider to retry without FallbackOpts when a rate
// limit error is encountered. This is useful for flex-tier processing where
// rate limits can be worked around by falling back to default tier.
type RetryOnRateLimit struct {
	genai.Provider

	FallbackOpts []genai.GenOption
}

// GenSync implements [genai.Provider].
func (r *RetryOnRateLimit) GenSync(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (genai.Result, error) {
	res, err := r.Provider.GenSync(ctx, msgs, opts...)
	if err != nil && isRateLimited(err) {
		return r.Provider.GenSync(ctx, msgs, mergeGenOptions(opts, r.FallbackOpts)...)
	}
	return res, err
}

// GenStream implements [genai.Provider].
func (r *RetryOnRateLimit) GenStream(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (replies iter.Seq[genai.Reply], done func() (genai.Result, error)) {
	fragments, finish := r.Provider.GenStream(ctx, msgs, opts...)
	return fragments, func() (genai.Result, error) {
		res, err := finish()
		if err != nil && isRateLimited(err) {
			fragments2, finish2 := r.Provider.GenStream(ctx, msgs, mergeGenOptions(opts, r.FallbackOpts)...)
			for range fragments2 {
			}
			return finish2()
		}
		return res, err
	}
}

// Unwrap returns the wrapped provider.
func (r *RetryOnRateLimit) Unwrap() genai.Provider {
	return r.Provider
}

// HideHTTPCode hides specific HTTP error codes from the reply.
type HideHTTPCode struct {
	genai.Provider

	StatusCode int
}

// Unwrap returns the wrapped provider.
func (h *HideHTTPCode) Unwrap() genai.Provider {
	return h.Provider
}

// GenSync implements [genai.Provider].
func (h *HideHTTPCode) GenSync(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (genai.Result, error) {
	resp, err := h.Provider.GenSync(ctx, msgs, opts...)
	if err != nil {
		if herr, ok := errors.AsType[*httpjson.Error](err); ok && herr.StatusCode == h.StatusCode {
			err = errors.New("hiding a HTTP error")
		}
	}
	return resp, err
}

// GenStream implements [genai.Provider].
func (h *HideHTTPCode) GenStream(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (replies iter.Seq[genai.Reply], done func() (genai.Result, error)) {
	fragments, finish := h.Provider.GenStream(ctx, msgs, opts...)
	return fragments, func() (genai.Result, error) {
		res, err := finish()
		if err != nil {
			if herr, ok := errors.AsType[*httpjson.Error](err); ok && herr.StatusCode == h.StatusCode {
				err = errors.New("hiding a HTTP error")
			}
		}
		return res, err
	}
}

//

// WriterToLog wraps t.Log() to implement [io.Writer].
type WriterToLog struct {
	T testing.TB
}

// Write logs p and reports that all bytes were consumed.
func (tw *WriterToLog) Write(p []byte) (n int, err error) {
	// Sadly the log output is attributed to this line.
	tw.T.Log(strings.TrimSpace(string(p)))
	return len(p), nil
}

var superVerbose = flag.Bool("superv", false, "super verbose; enables internaltest.Log() to log more")

// CleanupCloser registers c to be closed at the end of the test and reports any error.
func CleanupCloser(t testing.TB, c io.Closer) {
	t.Cleanup(func() {
		if err := c.Close(); err != nil {
			t.Errorf("Close: %v", err)
		}
	})
}

// AssertEmbeddingRetrieval checks that query is closer to relevant than unrelated
// using cosine similarity. The vectors must have equal, nonzero dimensions.
// Computation uses float64 and accounts for vector norms without modifying inputs.
func AssertEmbeddingRetrieval(t testing.TB, query, relevant, unrelated []float32) {
	if len(query) == 0 || len(relevant) != len(query) || len(unrelated) != len(query) {
		t.Fatalf("retrieval vectors have incompatible dimensions: query %d, relevant %d, unrelated %d", len(query), len(relevant), len(unrelated))
	}
	var sim, dis, a, b, d float64
	for i, v := range query {
		x, y, z := float64(v), float64(relevant[i]), float64(unrelated[i])
		sim += x * y
		dis += x * z
		a += x * x
		b += y * y
		d += z * z
	}
	sim /= math.Sqrt(a * b)
	dis /= math.Sqrt(a * d)
	if !(sim > dis) {
		t.Fatalf("relevant cosine similarity %g must exceed unrelated similarity %g", sim, dis)
	}
}

// init makes every test binary that uses the shared recording harness strict:
// unknown wire fields and finish reasons fail, and genai.Usage.Validate checks
// the token accounting contract. Production code stays lenient.
func init() {
	internal.BeLenient = false
}

// NoTransport fails the test on any HTTP request, for code that must not reach
// the network.
type NoTransport struct{ T testing.TB }

// RoundTrip implements [http.RoundTripper].
func (n NoTransport) RoundTrip(*http.Request) (*http.Response, error) {
	n.T.Error("unexpected HTTP request")
	return nil, errors.New("unexpected HTTP request")
}

// ErrSent is the error [SentTransport] returns.
var ErrSent = errors.New("request sent")

// SentTransport fails every request with [ErrSent], so a test tells a call that
// reached the network from one refused before it.
type SentTransport struct{}

// RoundTrip implements [http.RoundTripper].
func (SentTransport) RoundTrip(*http.Request) (*http.Response, error) {
	return nil, ErrSent
}

// ChatErrors yields the name and error of a GenSync call, then of a drained
// GenStream call, each with one text message.
func ChatErrors(t testing.TB, p genai.Provider) iter.Seq2[string, error] {
	return func(yield func(string, error) bool) {
		msgs := genai.Messages{genai.NewTextMessage("hi")}
		if _, err := p.GenSync(t.Context(), msgs); !yield("GenSync", err) {
			return
		}
		frags, finish := p.GenStream(t.Context(), msgs)
		for range frags {
		}
		_, err := finish()
		yield("GenStream", err)
	}
}

// PageExchange is one expected list request and its JSON response.
type PageExchange struct {
	Query string
	Body  string
	Link  string // Link is the optional Link response header.
}

// PageTransport serves scripted pages of a paginated listing.
type PageTransport struct {
	path  string
	pages []PageExchange
}

// NewPageTransport returns a transport that expects GET requests to path in the order of pages.
//
// The test fails if some pages are never requested.
func NewPageTransport(t *testing.T, path string, pages []PageExchange) *PageTransport {
	p := &PageTransport{path: path, pages: pages}
	t.Cleanup(func() {
		if len(p.pages) != 0 {
			t.Errorf("%d page requests were skipped", len(p.pages))
		}
	})
	return p
}

// RoundTrip implements [http.RoundTripper].
func (p *PageTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	if len(p.pages) == 0 {
		return nil, fmt.Errorf("unexpected request: %s", r.URL)
	}
	e := p.pages[0]
	p.pages = p.pages[1:]
	if r.Method != http.MethodGet || r.URL.Path != p.path || r.URL.RawQuery != e.Query {
		return nil, fmt.Errorf("request = %s %s, want GET %s?%s", r.Method, r.URL, p.path, e.Query)
	}
	h := http.Header{"Content-Type": {"application/json"}}
	if e.Link != "" {
		h.Set("Link", e.Link)
	}
	return &http.Response{StatusCode: http.StatusOK, Header: h, Body: io.NopCloser(strings.NewReader(e.Body))}, nil
}

// mergeGenOptions returns base with injected merged in.
//
// Injected options of a type absent from base are appended. For a type already in base, injected fills only
// the fields left unset in base so caller-supplied values win. base is not mutated.
func mergeGenOptions(base, injected []genai.GenOption) []genai.GenOption {
	if len(injected) == 0 {
		return base
	}
	out := slices.Clone(base)
	for _, inj := range injected {
		t := reflect.TypeOf(inj)
		idx := slices.IndexFunc(out, func(o genai.GenOption) bool { return reflect.TypeOf(o) == t })
		if idx == -1 {
			out = append(out, inj)
			continue
		}
		if merged := fillUnset(out[idx], inj); merged != nil {
			out[idx] = merged
		}
	}
	return out
}

// fillUnset returns a copy of dst with src's non-zero fields filling dst's zero fields.
//
// It returns nil when the options are not pointers to the same struct type, in which case dst is kept as-is.
func fillUnset(dst, src genai.GenOption) genai.GenOption {
	dv, sv := reflect.ValueOf(dst), reflect.ValueOf(src)
	if dv.Kind() != reflect.Pointer || sv.Kind() != reflect.Pointer || dv.IsNil() || sv.IsNil() ||
		dv.Elem().Kind() != reflect.Struct || dv.Elem().Type() != sv.Elem().Type() {
		return nil
	}
	out := reflect.New(dv.Elem().Type())
	out.Elem().Set(dv.Elem())
	ov, svElem := out.Elem(), sv.Elem()
	for i := range ov.NumField() {
		if ov.Field(i).CanSet() && ov.Field(i).IsZero() && !svElem.Field(i).IsZero() {
			ov.Field(i).Set(svElem.Field(i))
		}
	}
	return out.Interface().(genai.GenOption) //nolint:forcetypeassert // The value was constructed by this test helper.
}

func isRateLimited(err error) bool {
	if herr, ok := errors.AsType[*httpjson.Error](err); ok {
		if herr.StatusCode == http.StatusTooManyRequests || herr.StatusCode == http.StatusInternalServerError {
			return true
		}
	}
	// OpenAI sometimes returns rate limits as 400 with code "rate_limit_exceeded".
	return strings.Contains(err.Error(), "rate_limit_exceeded")
}

// envMode parses the RECORD environment variable.
func envMode() (myrecorder.Mode, error) {
	return myrecorder.ParseMode(os.Getenv("RECORD"))
}
