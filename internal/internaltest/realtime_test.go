// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for realtime recording helpers.

package internaltest

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/coder/websocket"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal/myrecorder"
	"github.com/maruel/genai/smoke"
)

func TestRedactOpenAILive(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		name, in, want string
	}{
		{
			"nested identifiers",
			`{"type":"response.event","event":{"type":"response.completed","response":{"id":"r","user":"user-x","prompt_cache_key":"live:project:x","safety_identifier":null}}}`,
			`{"event":{"response":{"id":"r","prompt_cache_key":"REDACTED","safety_identifier":null,"user":"REDACTED"},"type":"response.completed"},"type":"response.event"}`,
		},
		{
			"session id",
			`{"type":"session.started","session":{"id":"live_u0_x","expires_at":1}}`,
			`{"session":{"expires_at":1,"id":"REDACTED"},"type":"session.started"}`,
		},
		{
			"other event keeps user",
			`{"type":"conversation.item.added","item":{"user":"kept"}}`,
			`{"type":"conversation.item.added","item":{"user":"kept"}}`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if got := string(RedactOpenAILive(websocket.MessageText, []byte(tc.in))); got != tc.want {
				t.Fatalf("got %s, want %s", got, tc.want)
			}
		})
	}
}

func TestMaskRealtimeAudio(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		typ  websocket.MessageType
		in   string
		want string
	}{
		{
			name: "client audio append",
			typ:  websocket.MessageText,
			in:   `{"type":"input_audio_buffer.append","audio":"AQIDBA=="}`,
			want: `{"audio":"AAA=","type":"input_audio_buffer.append"}`,
		},
		{
			name: "server audio delta",
			typ:  websocket.MessageText,
			in:   `{"type":"response.output_audio.delta","delta":"AQIDBA==","response_id":"r"}`,
			want: `{"delta":"AAA=","response_id":"r","type":"response.output_audio.delta"}`,
		},
		{
			name: "server audio transcript",
			typ:  websocket.MessageText,
			in:   `{"type":"response.output_audio_transcript.delta","delta":"hello"}`,
			want: `{"type":"response.output_audio_transcript.delta","delta":"hello"}`,
		},
		{
			name: "gemini audio",
			typ:  websocket.MessageBinary,
			in:   `{"serverContent":{"modelTurn":{"parts":[{"inlineData":{"mimeType":"audio/pcm;rate=24000","data":"AQIDBA=="}}]}}}`,
			want: `{"serverContent":{"modelTurn":{"parts":[{"inlineData":{"data":"AAA=","mimeType":"audio/pcm;rate=24000"}}]}}}`,
		},
		{
			name: "interactions audio append",
			typ:  websocket.MessageText,
			in:   `{"event_type":"output.audio.append","data":"AQIDBA==","stream_id":"out_0"}`,
			want: `{"data":"AAA=","event_type":"output.audio.append","stream_id":"out_0"}`,
		},
		{
			name: "raw binary pcm",
			typ:  websocket.MessageBinary,
			in:   "\x01\x02\x03\x04",
			want: "\x00\x00",
		},
		{
			name: "not json text",
			typ:  websocket.MessageText,
			in:   "text",
			want: "text",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			got := string(MaskRealtimeAudio(tc.typ, []byte(tc.in)))
			if !slices.Equal([]byte(got), []byte(tc.want)) {
				t.Fatalf("got %s, want %s", got, tc.want)
			}
		})
	}
}

func TestRetainFailedRecording(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()
	src := filepath.Join(dir, "Realtime-setup.ndjson")
	if err := os.WriteFile(src, []byte("{}\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := retainFailedRecording(src); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(src); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("source still exists: %v", err)
	}
	if got, err := os.ReadFile(filepath.Join(dir, "Realtime-setup.failed.ndjson")); err != nil || string(got) != "{}\n" { //nolint:gosec // Test-owned path.
		t.Fatalf("failed recording: %q, %v", got, err)
	}
}

func TestRealtimeRecorder(t *testing.T) {
	t.Parallel()
	t.Run("ConnectRealtime", func(t *testing.T) {
		t.Parallel()
		t.Run("refusal before dialing leaves no fixture", func(t *testing.T) {
			t.Parallel()
			for _, mode := range []myrecorder.Mode{myrecorder.ModeReplay, myrecorder.ModeAll} {
				t.Run(fmt.Sprintf("mode=%q", mode), func(t *testing.T) {
					t.Parallel()
					dir := t.TempDir()
					p := &refusingProvider{}
					r := &RealtimeRecorder{
						Provider: p,
						T:        t,
						Target:   "ws://127.0.0.1:1/",
						Dir:      dir,
						Mode:     mode,
						Mutation: func(opts []genai.RealtimeOption, endpoint string) []genai.RealtimeOption {
							p.endpoints = append(p.endpoints, endpoint)
							return opts
						},
					}
					_, err := r.ConnectRealtime(smoke.WithRealtimeSessionName(t.Context(), "setup"), genai.RealtimeTurnManual)
					if _, ok := errors.AsType[*base.ErrNotSupported](err); !ok {
						t.Fatalf("ConnectRealtime() = %v, want ErrNotSupported", err)
					}
					if !slices.Equal(p.endpoints, []string{deadEndpoint}) {
						t.Fatalf("endpoints = %q", p.endpoints)
					}
					if entries, err := os.ReadDir(dir); err != nil || len(entries) != 0 {
						t.Fatalf("fixtures = %v, %v", entries, err)
					}
					if r.opened["setup"] != 1 {
						t.Fatalf("opened = %v", r.opened)
					}
				})
			}
		})
	})
	t.Run("CheckRealtimeProbes", func(t *testing.T) {
		t.Parallel()
		probes := []smoke.RealtimeProbeResult{
			{Probe: smoke.RealtimeProbeSetup},
			{Probe: smoke.RealtimeProbeImage, Skipped: true, Reason: "session does not accept image input"},
		}
		check := func(t *testing.T, dir string, mode myrecorder.Mode, got []smoke.RealtimeProbeResult) []string {
			tb := &errorsTB{TB: t}
			r := &RealtimeRecorder{T: tb, Dir: dir, Mode: mode}
			r.CheckRealtimeProbes(got)
			return tb.errs
		}
		t.Run("valid", func(t *testing.T) {
			t.Parallel()
			dir := t.TempDir()
			if errs := check(t, dir, myrecorder.ModeAll, probes); len(errs) != 0 {
				t.Fatal(errs)
			}
			if errs := check(t, dir, myrecorder.ModeReplay, probes); len(errs) != 0 {
				t.Fatal(errs)
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()
			t.Run("missing", func(t *testing.T) {
				t.Parallel()
				dir := t.TempDir()
				if errs := check(t, dir, myrecorder.ModeReplay, probes); len(errs) != 1 {
					t.Fatalf("errors = %q", errs)
				}
				if _, err := os.Stat(filepath.Join(dir, RealtimeProbesFile)); !errors.Is(err, fs.ErrNotExist) {
					t.Fatalf("replay wrote the outcomes: %v", err)
				}
			})
			t.Run("different", func(t *testing.T) {
				t.Parallel()
				dir := t.TempDir()
				check(t, dir, myrecorder.ModeAll, probes)
				failed := slices.Clone(probes)
				failed[1] = smoke.RealtimeProbeResult{Probe: smoke.RealtimeProbeImage, Failed: true, Reason: "timeout"}
				if errs := check(t, dir, myrecorder.ModeReplay, failed); len(errs) != 1 {
					t.Fatalf("errors = %q", errs)
				}
			})
		})
	})
}

// errorsTB collects Errorf calls instead of failing the test.
type errorsTB struct {
	testing.TB

	errs []string
}

func (e *errorsTB) Errorf(format string, args ...any) {
	e.errs = append(e.errs, fmt.Sprintf(format, args...))
}

// refusingProvider refuses every realtime session before dialing.
type refusingProvider struct {
	genai.Provider

	endpoints []string
}

func (p *refusingProvider) ConnectRealtime(context.Context, ...genai.RealtimeOption) (genai.RealtimeSession, error) {
	return nil, &base.ErrNotSupported{Options: []string{"RealtimeTurnDetection"}}
}
