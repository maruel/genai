// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// HTTP recording: go-vcr cassettes, credential scrubbing, request matching, Cloudflare trimming

// Package httprecord provides safe HTTP recording logic for users that was to understand the API and do smoke
// tests.
//
// It is known to be safe from saving API keys and credentials.
package httprecord

import (
	"bytes"
	"io"
	"mime"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"gopkg.in/dnaeon/go-vcr.v4/pkg/cassette"
	"gopkg.in/dnaeon/go-vcr.v4/pkg/recorder"
)

// New starts an HTTP records and/or playback HTTP session.
//
// It drops from recording and ignores during playback:
//
//   - Host port number (llamacpp and ollama).
//   - HTTP request headers: "Authorization", "X-Api-Key", "X-Goog-Api-Key", "X-Key", "X-Request-Id".
//   - HTTP response header: "Anthropic-Organization-Id", "Date", "Request-Id", "Set-Cookie".
//   - Cloudflare's account ID in the URL path
//   - Multipart boundary: playback matches a request whose boundary differs from the recording's.
//   - Empty recordings are not saved.
//
// Don't forget to call Stop()!
func New(path string, h http.RoundTripper, opts ...recorder.Option) (*recorder.Recorder, error) {
	args := make([]recorder.Option, 0, 7+len(opts))
	args = append(args,
		recorder.WithHook(trimResponseHeaders, recorder.AfterCaptureHook),
		recorder.WithHook(trimRecordingCloudflare, recorder.AfterCaptureHook),
		recorder.WithHook(trimRecordingHostPort, recorder.AfterCaptureHook),
		recorder.WithSkipRequestLatency(true),
		recorder.WithRealTransport(h),
		recorder.WithMatcher(matchWithBody),
		recorder.WithFS(&skipEmptyFS{fs: cassette.NewDiskFS()}),
	)
	return recorder.New(path, append(args, opts...)...)
}

// TB is a subset of testing.TB.
type TB interface {
	Cleanup(f func())
	Error(args ...any)
	Fatal(args ...any)
	Name() string
}

// Wrap returns a wrapper that records HTTP requests and saves them in testdata/<testname>.yaml.
//
// It is only meant to be used in tests.
func Wrap(t TB, opts ...recorder.Option) func(h http.RoundTripper) http.RoundTripper {
	return func(h http.RoundTripper) http.RoundTripper {
		name := strings.ReplaceAll(strings.ReplaceAll(t.Name(), "/", string(os.PathSeparator)), ":", "-")
		r, err := New(filepath.Join("testdata", name), h, opts...)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err2 := r.Stop(); err2 != nil {
				t.Error(err2)
			}
		})
		return r
	}
}

type skipEmptyFS struct {
	fs cassette.FS
}

func (c *skipEmptyFS) ReadFile(name string) ([]byte, error) {
	return c.fs.ReadFile(name)
}

func (c *skipEmptyFS) WriteFile(name string, data []byte) error {
	if bytes.Contains(data, []byte("interactions: []")) {
		// Do not save files without an interaction.
		return nil
	}
	// Skip write if content is unchanged to avoid unnecessary file touches
	// (important for ModeReplayWithNewEpisodes which always calls persistCassette).
	if existing, err := c.fs.ReadFile(name); err == nil && bytes.Equal(existing, data) {
		return nil
	}
	if d := filepath.Dir(name); d != "." {
		if err := os.MkdirAll(d, 0o750); err != nil {
			return err
		}
	}
	return c.fs.WriteFile(name, data)
}

func (c *skipEmptyFS) IsFileExists(name string) bool {
	return c.fs.IsFileExists(name)
}

// Trimmers.

func trimResponseHeaders(i *cassette.Interaction) error {
	// Authentication via API keys.
	i.Request.Headers.Del("Authorization")
	i.Request.Headers.Del("Chatgpt-Account-Id")
	i.Request.Headers.Del("X-Api-Key")
	i.Request.Headers.Del("X-Goog-Api-Key")
	i.Request.Headers.Del("X-Key")
	// OMG What are they thinking? This happens on HTTP 302 redirect when fetching Veo generated videos:
	i.Response.Headers.Del("X-Goog-Api-Key")
	// Personal information.
	i.Response.Headers.Del("Anthropic-Organization-Id")
	i.Response.Headers.Del("Openai-Organization")
	i.Response.Headers.Del("Openai-Project")
	// The cookie may be used for authentication?
	i.Response.Headers.Del("Set-Cookie")

	// Noise.
	i.Request.Headers.Del("X-Request-ID")
	i.Response.Headers.Del("Date")
	i.Response.Headers.Del("Inference-Id")
	i.Response.Headers.Del("Request-Id")
	i.Response.Headers.Del("X-Ds-Trace-Id")
	i.Response.Headers.Del("X-Ms-Request-Id")
	i.Response.Headers.Del("X-Request-ID")
	i.Response.Duration = i.Response.Duration.Round(time.Millisecond)
	return nil
}

var reCloudflareAccount = regexp.MustCompile(`/accounts/[0-9a-fA-F]{32}/`)

func trimRecordingCloudflare(i *cassette.Interaction) error {
	// Zap the account ID from the URL path before saving.
	i.Request.URL = reCloudflareAccount.ReplaceAllString(i.Request.URL, "/accounts/ACCOUNT_ID/")
	return nil
}

// trimRecordingHostPort is a recorder.HookFunc to remove the port number when recording.
func trimRecordingHostPort(i *cassette.Interaction) error {
	i.Request.Host = strings.Split(i.Request.Host, ":")[0]
	u, err := url.Parse(i.Request.URL)
	if err != nil {
		return err
	}
	u.Host = strings.Split(u.Host, ":")[0]
	i.Request.URL = u.String()
	return nil
}

// Matchers.

// matchIgnorePort is a recorder.MatcherFunc that ignore the host port number. This is useful for locally
// hosted LLM providers like llamacpp and ollama.
func matchIgnorePort(r *http.Request, i cassette.Request) bool { //nolint:gocritic // hugeParam: signature imposed by cassette matcher.
	r = r.Clone(r.Context())
	r.URL.Host = strings.Split(r.URL.Host, ":")[0]
	r.Host = strings.Split(r.Host, ":")[0]
	return matchCassetteCloudflare(r, i)
}

func matchCassetteCloudflare(r *http.Request, i cassette.Request) bool { //nolint:gocritic // hugeParam: signature imposed by cassette matcher.
	r = r.Clone(r.Context())
	// When matching, ignore the account ID from the URL path.
	r.URL.Path = reCloudflareAccount.ReplaceAllString(r.URL.Path, "/accounts/ACCOUNT_ID/")
	return defaultMatcher(r, i)
}

var defaultMatcher = cassette.NewDefaultMatcher(cassette.WithIgnoreHeaders("Authorization", http.CanonicalHeaderKey("ChatGPT-Account-ID"), "X-Api-Key", "X-Goog-Api-Key", "X-Key", "X-Request-Id"))

// matchWithBody wraps the default matcher chain and adds request body comparison.
func matchWithBody(r *http.Request, i cassette.Request) bool { //nolint:gocritic // hugeParam: signature imposed by cassette matcher.
	// Compare request bodies first, before matchIgnorePort consumes the body.
	if r.Body != nil {
		b, err := io.ReadAll(r.Body)
		if err != nil {
			return false
		}
		_ = r.Body.Close()
		r.Body = io.NopCloser(bytes.NewReader(b))
		matchMultipartBoundary(r, &i)
		// Trim trailing whitespace added by YAML literal block scalars.
		if strings.TrimSpace(string(b)) != strings.TrimSpace(i.Body) {
			return false
		}
		// Normalize i.Body to the actual request body so the downstream
		// defaultMatcher (which does exact comparison) will also match.
		i.Body = string(b)
	} else if i.Body != "" {
		return false
	}
	return matchIgnorePort(r, i)
}

// matchMultipartBoundary rewrites the recorded multipart boundary to the live
// request's, so a request using multipart.Writer's random boundary matches its
// recording.
func matchMultipartBoundary(r *http.Request, i *cassette.Request) {
	live := multipartBoundary(r.Header.Get("Content-Type"))
	rec := multipartBoundary(i.Headers.Get("Content-Type"))
	if live == "" || rec == "" || live == rec {
		return
	}
	n := strings.Count(i.Body, "--"+rec)
	i.Body = strings.ReplaceAll(i.Body, "--"+rec, "--"+live)
	if i.ContentLength > 0 {
		i.ContentLength += int64(n * (len(live) - len(rec)))
	}
	h := i.Headers.Clone()
	h.Set("Content-Type", strings.Replace(h.Get("Content-Type"), rec, live, 1))
	i.Headers = h
}

func multipartBoundary(contentType string) string {
	t, params, err := mime.ParseMediaType(contentType)
	if err != nil || !strings.HasPrefix(t, "multipart/") {
		return ""
	}
	return params["boundary"]
}
