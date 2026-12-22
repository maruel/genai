// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// subprocess recording: NDJSON stdout fixtures, replay, line sanitizer, genai.Starter wrapper

// Package subprocessrecord provides recording and replay of subprocess I/O for
// CLI-based providers (claudecode, codex, dsh, opencode).
//
// It is the subprocess analog of httprecord: httprecord wraps
// http.RoundTripper, subprocessrecord wraps [genai.Starter].
//
// In record mode the real subprocess is launched and its stdout is teed into an
// NDJSON file. In replay mode the fixture is read back without launching any
// subprocess.
package subprocessrecord

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sync/atomic"

	"github.com/maruel/genai"
)

// Recorder records or replays subprocess I/O.
//
// Use Wrap as a [genai.ProviderOptionStarterWrapper]:
//
//	rec, err := subprocessrecord.New("testdata/scenario", nil)
//	if err != nil {
//		log.Print(err)
//		return
//	}
//	defer func() {
//		if err := rec.Stop(); err != nil {
//			log.Print(err)
//		}
//	}()
//	ctx := context.Background()
//	opts := []genai.ProviderOption{genai.ProviderOptionStarterWrapper(rec.Wrap)}
//	c, err := codex.New(ctx, opts...)
//	if err != nil {
//		log.Print(err)
//		return
//	}
//	defer func() {
//		if err := c.Close(); err != nil {
//			log.Print(err)
//		}
//	}()
type Recorder struct {
	fixture  string
	replay   bool
	sanitize LineSanitizer
}

// New creates a Recorder for the given path.
//
// The path should not include the ".ndjson" extension; it is appended
// automatically. A non-empty fixture is replayed. Empty fixtures are removed
// because they are incomplete recordings, then recorded again. If sanitize is
// non-nil, it transforms each recorded line before persistence.
func New(path string, sanitize LineSanitizer) (*Recorder, error) {
	fixture := path + ".ndjson"
	r := &Recorder{fixture: fixture, sanitize: sanitize}
	st, err := os.Stat(fixture)
	if err == nil && st.Size() != 0 {
		r.replay = true
		return r, nil
	}
	if err == nil {
		if err := os.Remove(fixture); err != nil {
			return nil, fmt.Errorf("remove empty fixture: %w", err)
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return nil, fmt.Errorf("stat fixture: %w", err)
	}
	return r, nil
}

// Stop is called when the recording session is done.
//
// It discards an empty fixture because it is an incomplete recording and must
// never be replayed.
func (r *Recorder) Stop() error {
	if r.replay {
		return nil
	}
	st, err := os.Stat(r.fixture)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("stat fixture: %w", err)
	}
	if st.Size() == 0 {
		if err := os.Remove(r.fixture); err != nil {
			return fmt.Errorf("remove empty fixture: %w", err)
		}
	}
	return nil
}

// Wrap returns a starter that either records subprocess I/O or replays the
// fixture.
//
// It implements the [genai.ProviderOptionStarterWrapper] signature.
func (r *Recorder) Wrap(inner genai.Starter) genai.Starter {
	if r.replay {
		return func(_ context.Context, _ []string) (io.WriteCloser, io.ReadCloser, func() error, error) {
			return replayFixture(r.fixture)
		}
	}
	return func(ctx context.Context, args []string) (io.WriteCloser, io.ReadCloser, func() error, error) {
		stdin, stdout, wait, err := inner(ctx, args)
		if err != nil {
			return nil, nil, nil, err
		}
		if err := os.MkdirAll(filepath.Dir(r.fixture), 0o750); err != nil {
			return nil, nil, nil, err
		}
		f, err := os.Create(r.fixture)
		if err != nil {
			return nil, nil, nil, err
		}
		rc := &recordingReadCloser{file: f, orig: stdout, sanitize: r.sanitize}
		return stdin, rc, wait, nil
	}
}

// LineSanitizer transforms one recorded stdout line without changing the data
// returned to the subprocess client.
type LineSanitizer func([]byte) ([]byte, error)

func replayFixture(fixture string) (io.WriteCloser, io.ReadCloser, func() error, error) {
	f, err := os.Open(fixture) //nolint:gosec // Caller-owned fixture path.
	if err != nil {
		return nil, nil, nil, err
	}
	// Wait owns stdout cleanup, as it does for a real subprocess.
	return &discardWriteCloser{}, io.NopCloser(f), f.Close, nil
}

// discardWriteCloser accepts replay input until the client closes stdin.
type discardWriteCloser struct {
	closed atomic.Bool
}

func (d *discardWriteCloser) Write(p []byte) (int, error) {
	if d.closed.Load() {
		return 0, io.ErrClosedPipe
	}
	return len(p), nil
}

func (d *discardWriteCloser) Close() error {
	d.closed.Store(true)
	return nil
}

// recordingReadCloser returns raw subprocess output while recording sanitized lines.
type recordingReadCloser struct {
	file     *os.File
	orig     io.ReadCloser
	sanitize LineSanitizer
	pending  []byte
}

func (r *recordingReadCloser) Read(p []byte) (int, error) {
	n, readErr := r.orig.Read(p)
	if n != 0 {
		r.pending = append(r.pending, p[:n]...)
		if err := r.writeCompleteLines(readErr != nil); err != nil {
			return n, err
		}
	}
	return n, readErr
}

func (r *recordingReadCloser) Close() error {
	return errors.Join(r.writeCompleteLines(true), r.orig.Close(), r.file.Close())
}

func (r *recordingReadCloser) writeCompleteLines(flush bool) error {
	for {
		i := bytes.IndexByte(r.pending, '\n')
		if i < 0 {
			if !flush || len(r.pending) == 0 {
				return nil
			}
			i = len(r.pending)
		}
		line := r.pending[:i]
		if r.sanitize != nil {
			var err error
			line, err = r.sanitize(line)
			if err != nil {
				return fmt.Errorf("sanitize subprocess output: %w", err)
			}
		}
		if _, err := r.file.Write(line); err != nil {
			return fmt.Errorf("record subprocess output: %w", err)
		}
		if i < len(r.pending) {
			if _, err := r.file.Write([]byte{'\n'}); err != nil {
				return fmt.Errorf("record subprocess newline: %w", err)
			}
			r.pending = r.pending[i+1:]
		} else {
			r.pending = r.pending[:0]
		}
	}
}
