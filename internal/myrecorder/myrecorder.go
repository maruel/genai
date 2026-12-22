// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// go-vcr recorder: record modes, cassette paths, polling trim, orphaned cassette detection

// Package myrecorder has HTTP recording logic. It is in a separate package because I only want tests to
// depend on it so that genai users do not link with go-vcr by default but it is not using testing.T so it
// can't be in internaltest
package myrecorder

import (
	"fmt"
	"io"
	"io/fs"
	"maps"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/maruel/roundtrippers"
	"gopkg.in/dnaeon/go-vcr.v4/pkg/cassette"
	"gopkg.in/dnaeon/go-vcr.v4/pkg/recorder"

	"github.com/maruel/genai/httprecord"
)

// Mode selects whether recorders replay or record fixtures. The RECORD
// environment variable holds it; parse it with [ParseMode].
type Mode string

const (
	// ModeReplay is the default: recorders replay existing fixtures.
	ModeReplay Mode = ""
	// ModeFailureOnly records missing fixtures and replays the existing ones.
	ModeFailureOnly Mode = "failure_only"
	// ModeAll records every fixture again.
	ModeAll Mode = "all"
)

// ParseMode returns the [Mode] named by s and rejects unknown values.
func ParseMode(s string) (Mode, error) {
	switch m := Mode(s); m {
	case ModeReplay, ModeFailureOnly, ModeAll:
		return m, nil
	default:
		return "", fmt.Errorf("invalid RECORD value %q; expected \"all\" or \"failure_only\"", s)
	}
}

// Records represents HTTP recordings.
type Records struct {
	Mode Mode // Immutable

	root        string
	mu          sync.Mutex
	preexisting map[string]struct{}
	recorded    map[string]struct{}
}

// NewRecords creates a new recorder that records according to mode.
func NewRecords(root string, mode Mode) (*Records, error) {
	r := &Records{Mode: mode, root: root, preexisting: make(map[string]struct{}), recorded: make(map[string]struct{})}
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err == nil && !d.IsDir() && strings.HasSuffix(path, ".yaml") {
			r.preexisting[path[len(root)+1:]] = struct{}{}
		}
		return err
	})
	if os.IsNotExist(err) {
		return r, nil
	}
	return r, err
}

// Close finalizes all recordings.
func (r *Records) Close() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	for f := range r.recorded {
		delete(r.preexisting, f)
	}
	if len(r.preexisting) != 0 {
		return &orphanedError{root: r.root, name: slices.Sorted(maps.Keys(r.preexisting))}
	}
	return nil
}

// Signal writes a signal marker to the recording.
func (r *Records) Signal(name string) error {
	if name == "" {
		return nil
	}
	r.mu.Lock()
	_, ok := r.recorded[name+".yaml"]
	r.recorded[name+".yaml"] = struct{}{}
	r.mu.Unlock()
	if ok {
		return fmt.Errorf("refusing duplicate %q", name)
	}
	return nil
}

// Record records and replays HTTP requests.
//
// [Records.Mode] controls recording behavior:
//   - [ModeAll]: forcibly re-record all cassettes into <root>/<testname>.yaml.
//   - [ModeFailureOnly]: replay existing interactions; missing ones are
//     recorded as new episodes ([recorder.ModeReplayWithNewEpisodes]). The
//     cassette is only saved when interactions were added or changed.
//
// It ignores the port number in the URL both for recording and playback so it
// works with local services like ollama and llama-server.
//
// Don't forget to call Stop()!
func (r *Records) Record(name string, h http.RoundTripper, opts ...recorder.Option) (*Recorder, error) {
	name = strings.ReplaceAll(strings.ReplaceAll(name, "/", string(os.PathSeparator)), ":", "-")
	var mode recorder.Mode
	switch r.Mode {
	case ModeReplay:
		mode = recorder.ModeRecordOnce
	case ModeFailureOnly:
		mode = recorder.ModeReplayWithNewEpisodes
	case ModeAll:
		mode = recorder.ModeRecordOnly
	}
	// Wrap the transport with retry logic during recording to prevent
	// rate-limited responses from being persisted in cassettes.
	inner := h
	if r.Mode != ModeReplay {
		inner = &roundtrippers.Retry{
			Transport: h,
			Policy: &roundtrippers.ExponentialBackoff{
				MaxTryCount: 10,
				MaxDuration: 5 * time.Minute,
				Exp:         2,
			},
		}
	}
	args := []recorder.Option{
		recorder.WithMode(mode),
	}
	if err := r.Signal(name); err != nil {
		return nil, err
	}
	rec, err := httprecord.New(filepath.Join(r.root, name), inner, append(args, opts...)...)
	if err != nil {
		return nil, err
	}
	return &Recorder{Recorder: rec, name: name + ".yaml", root: r.root}, nil
}

// TrimPolls returns a recorder option that shortens polling loops in saved
// cassettes.
//
// In a run of consecutive interactions with the same method, URL and body, it
// keeps the first two and the last, which holds the final state. A live poll
// can repeat thousands of times; replay then exercises the pending path once
// before reaching the result.
func TrimPolls() recorder.Option {
	const keep = 2
	var prev *cassette.Interaction
	run := 0
	return recorder.WithHook(func(i *cassette.Interaction) error {
		if prev != nil && prev.Request.Method == i.Request.Method && prev.Request.URL == i.Request.URL && prev.Request.Body == i.Request.Body {
			run++
			// prev is neither among the first keep nor the last of the run.
			if run-1 > keep {
				prev.DiscardOnSave = true
			}
		} else {
			run = 1
		}
		prev = i
		return nil
	}, recorder.BeforeSaveHook)
}

type orphanedError struct {
	root string
	name []string
}

func (e *orphanedError) Error() string {
	return fmt.Sprintf("Found orphaned recordings in %s:\n- %s", e.root, strings.Join(e.name, "\n- "))
}

//

// Recorder wraps the POST body in the error message.
//
// It is a [http.RoundTripper].
type Recorder struct {
	*recorder.Recorder

	name string
	root string
}

// CassettePath returns the absolute path to the cassette file.
func (r *Recorder) CassettePath() string {
	return filepath.Join(r.root, r.name)
}

// Name returns the recording name (includes .yaml suffix).
func (r *Recorder) Name() string {
	return r.name
}

// RoundTrip implements [http.RoundTripper].
func (r *Recorder) RoundTrip(req *http.Request) (*http.Response, error) {
	resp, err := r.Recorder.RoundTrip(req)
	if err != nil && req.GetBody != nil {
		if body, _ := req.GetBody(); body != nil {
			defer func() { _ = body.Close() }()
			b, _ := io.ReadAll(body)
			err = fmt.Errorf("%w; cassette %q; body:\n %s", err, r.name, string(b))
		}
	}
	return resp, err
}

func (r *Recorder) Unwrap() http.RoundTripper {
	return r.Recorder
}
