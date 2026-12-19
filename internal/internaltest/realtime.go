// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Realtime WebSocket recording for provider tests.

package internaltest

import (
	"context"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io/fs"
	"iter"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/coder/websocket"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/realtime"
	"github.com/maruel/genai/smoke"
	"github.com/maruel/genai/websocketrecord"
)

// RealtimeRecorder records or replays each realtime WebSocket session opened
// through Provider.
//
// One fixture is created per ConnectRealtime call, named after the session:
// ctx must carry a name from [smoke.WithRealtimeSessionName], and the fixture
// is Dir/Realtime-<name>.ndjson. The second session opened under the same name
// is Realtime-<name>-2.ndjson, and so on, so a session added under a new name
// leaves the other fixtures in place. Mutation adds the recording proxy
// endpoint to opts before the provider connects.
//
// When Updating is true, existing fixtures are replaced, and a session is
// recorded even where no fixture exists. Otherwise a call that the provider
// refuses before dialing returns the refusal without a fixture, and any other
// missing fixture fails unless RECORD is set. Set it from [UpdatingRecordings] so that cassettes
// follow RECORD and not -update-scoreboard, which only refreshes the scoreboard.
// A failed session keeps its recording as Realtime-<name>.failed.ndjson. Audio
// payloads are replaced with a two-byte marker so fixtures stay small; event
// structure and transcripts are preserved.
type RealtimeRecorder struct {
	genai.Provider

	T        testing.TB
	Target   string
	Dir      string
	Updating bool
	Mutation func(opts []genai.RealtimeOption, endpoint string) []genai.RealtimeOption
	// Skip identifies the client keepalives the provider's sessions send on
	// their own, which fixtures leave out. Nil records every client message.
	Skip websocketrecord.SkipFunc
	// Normalize rewrites provider-specific payload content, such as account
	// identifiers, after [MaskRealtimeAudio]. Nil keeps the masked payload.
	Normalize websocketrecord.NormalizeFunc

	mu sync.Mutex
	// opened counts the sessions opened under each name.
	opened map[string]int
}

// ConnectRealtime implements [genai.Provider].
func (r *RealtimeRecorder) ConnectRealtime(ctx context.Context, opts ...genai.RealtimeOption) (genai.RealtimeSession, error) {
	name := smoke.RealtimeSessionName(ctx)
	if !filepath.IsLocal(name) || strings.ContainsAny(name, `/\`) {
		r.T.Fatalf("realtime session name %q must be a file name; set it with smoke.WithRealtimeSessionName", name)
	}
	r.mu.Lock()
	if r.opened == nil {
		r.opened = map[string]int{}
	}
	r.opened[name]++
	if n := r.opened[name]; n > 1 {
		name += "-" + strconv.Itoa(n)
	}
	r.mu.Unlock()
	path := filepath.Join(r.Dir, "Realtime-"+name)
	if r.Updating {
		if err := os.Remove(path + ".ndjson"); err != nil && !errors.Is(err, fs.ErrNotExist) {
			return nil, fmt.Errorf("remove realtime recording: %w", err)
		}
	} else if _, err := os.Stat(path + ".ndjson"); errors.Is(err, fs.ErrNotExist) {
		// A refusal before dialing needs no fixture. Asking with an endpoint that
		// cannot connect tells it apart from a session without risking a live call.
		if r.Mutation != nil {
			if _, err := r.Provider.ConnectRealtime(ctx, r.Mutation(slices.Clone(opts), deadEndpoint)...); err != nil {
				if _, ok := errors.AsType[*base.ErrNotSupported](err); ok {
					return nil, err
				}
			}
		}
		// A missing fixture means the flow opens a session it did not open when
		// recorded. Failing says so; skipping would make a gap look like a
		// confirmation. Recording takes a deliberate RECORD so a flow change cannot
		// turn into a live call.
		if os.Getenv("RECORD") == "" {
			r.T.Fatalf("missing realtime recording %s; record it with RECORD=failure_only scoped to this model", path+".ndjson")
		}
	} else if err != nil {
		return nil, fmt.Errorf("stat realtime recording: %w", err)
	}
	markRecording(r.T, path+".ndjson")
	rec, err := websocketrecord.New(path)
	if err != nil {
		return nil, err
	}
	rec.Normalize = MaskRealtimeAudio
	if n := r.Normalize; n != nil {
		rec.Normalize = func(typ websocket.MessageType, data []byte) []byte {
			return n(typ, MaskRealtimeAudio(typ, data))
		}
	}
	rec.Skip = r.Skip
	r.T.Cleanup(func() {
		err := rec.Close()
		if r.T.Failed() && !rec.IsReplay() {
			err = errors.Join(err, retainFailedRecording(path+".ndjson"))
		}
		if err != nil {
			r.T.Error(err)
		}
	})
	if err := rec.Start(r.Target); err != nil {
		return nil, errors.Join(err, rec.Discard())
	}
	if r.Mutation == nil {
		return nil, errors.Join(errors.New("realtime recorder requires an endpoint mutation"), rec.Discard())
	}
	opts = r.Mutation(opts, rec.WSURL())
	s, err := r.Provider.ConnectRealtime(ctx, opts...)
	if err != nil {
		// A refusal, from genai or a server close, is a result: keep the exchange,
		// and the name it took, so replay reproduces the refusal instead of asking
		// again. Any other failure must not leave a fixture that
		// the next run replays as one, unless re-recording.
		_, unsupported := errors.AsType[*base.ErrNotSupported](err)
		_, closed := errors.AsType[*realtime.CloseError](err)
		var cerr error
		if r.Updating || unsupported || closed {
			cerr = rec.Close()
		} else {
			cerr = rec.Discard()
		}
		// A replay deviation also ends the session, so it fails the test rather
		// than join err, which the caller would take for the provider's answer.
		if cerr != nil {
			r.T.Error(cerr)
		}
		return nil, err
	}
	if rec.IsReplay() {
		return &replaySession{RealtimeSession: s}, nil
	}
	return s, nil
}

// deadEndpoint refuses connections, so a provider that accepts its options
// fails to dial instead of reaching a server.
const deadEndpoint = "ws://127.0.0.1:1/"

// Unwrap returns the wrapped provider.
func (r *RealtimeRecorder) Unwrap() genai.Provider {
	return r.Provider
}

// BackgroundToolTurn asks s for a call of the non-blocking tool with prompt and
// requires the call's turn to end before the result; earlier filler turns do
// not count. It then sends result and requires the reply as a new response.
// It returns the reply's text and output transcript.
func BackgroundToolTurn(t *testing.T, s genai.RealtimeSession, prompt, tool, result string) string {
	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Minute)
	defer cancel()
	next, stop := iter.Pull2(s.Receive(ctx))
	defer stop()
	if err := s.Send(ctx, genai.RealtimeInputContent{Text: prompt, Generate: true}); err != nil {
		t.Fatal(err)
	}
	var call genai.ToolCall
	turnDone := false
	for call.ID == "" || !turnDone {
		e, err, ok := next()
		if !ok || err != nil {
			t.Fatalf("waiting for the background call: %v", err)
		}
		switch e.Kind {
		case genai.RealtimeEventContentToolCalls:
			if len(e.Content.ToolCalls) != 1 || e.Content.ToolCalls[0].Name != tool || call.ID != "" {
				t.Fatalf("tool calls %+v", e.Content.ToolCalls)
			}
			call = e.Content.ToolCalls[0]
		case genai.RealtimeEventTurnDone:
			turnDone = call.ID != ""
		case genai.RealtimeEventError:
			t.Fatal(e.Error)
		default:
		}
	}
	if err := s.Send(ctx, genai.RealtimeInputContent{ToolResults: []genai.ToolCallResult{{ID: call.ID, Name: call.Name, Result: result}}}); err != nil {
		t.Fatal(err)
	}
	// done holds final texts; delta holds the deltas a final text replaces.
	var done, delta strings.Builder
	for {
		e, err, ok := next()
		if !ok || err != nil {
			t.Fatalf("waiting for the reply: %v", err)
		}
		switch e.Kind {
		case genai.RealtimeEventContentText, genai.RealtimeEventTranscriptOutput:
			if e.Content.Final {
				delta.Reset()
				done.WriteString(e.Content.Text)
			} else {
				delta.WriteString(e.Content.Text)
			}
		case genai.RealtimeEventContentToolCalls:
			t.Fatalf("unexpected tool calls %+v", e.Content.ToolCalls)
		case genai.RealtimeEventTurnDone:
			if done.Len()+delta.Len() != 0 {
				return done.String() + delta.String()
			}
		case genai.RealtimeEventError:
			t.Fatal(e.Error)
		default:
		}
	}
}

// replaySession marks a session that replays a recording. Consumers skip the
// playback-speed pacing that only a live server needs.
type replaySession struct {
	genai.RealtimeSession
}

// IsReplay reports that the session replays a recording.
func (r *replaySession) IsReplay() bool { return true }

// Unwrap returns the provider session, for its provider-specific methods.
func (r *replaySession) Unwrap() genai.RealtimeSession { return r.RealtimeSession }

// realtimeAudioMarker is base64 for two zero PCM16 bytes.
const realtimeAudioMarker = "AAA="

// MaskRealtimeAudio replaces realtime PCM payloads with a two-byte marker.
//
// It recognizes PCM by its field name, its audio MIME type, or an event type
// ending in "audio.delta" or "audio.append". It preserves event types and
// ordering while removing the large base64 audio blobs from recordings. A
// binary message that is not JSON is raw PCM, as MOSS-Live sends, and becomes
// two zero bytes. Text, transcripts, tool calls and metadata are unchanged.
// Unrecognized text payloads are returned unchanged.
func MaskRealtimeAudio(typ websocket.MessageType, data []byte) []byte {
	v, err := decodeJSONObject(data)
	if err != nil {
		if typ == websocket.MessageBinary && len(data) != 0 {
			return []byte{0, 0}
		}
		return data
	}
	if !maskRealtimeAudio(v) {
		return data
	}
	out, err := json.Marshal(v, internal.JSONMarshalOptions)
	if err != nil {
		return data
	}
	return out
}

func decodeJSONObject(data []byte) (any, error) {
	var v any
	if err := json.Unmarshal(data, &v, internal.RawNumbers); err != nil {
		return nil, err
	}
	return v, nil
}

func maskRealtimeAudio(v any) bool {
	changed := false
	switch x := v.(type) {
	case map[string]any:
		event := ""
		if s, ok := x["type"].(string); ok {
			event = s
		} else if s, ok := x["event_type"].(string); ok {
			event = s
		}
		mimeType, _ := x["mimeType"].(string)
		for k, value := range x {
			s, isString := value.(string)
			if isString && s != realtimeAudioMarker {
				switch {
				case k == "audio":
					x[k] = realtimeAudioMarker
					changed = true
				case k == "delta" && strings.HasSuffix(event, "audio.delta"):
					x[k] = realtimeAudioMarker
					changed = true
				case k == "data" && (strings.HasPrefix(mimeType, "audio/") || strings.HasSuffix(event, "audio.append")):
					x[k] = realtimeAudioMarker
					changed = true
				default:
					changed = maskRealtimeAudio(value) || changed
				}
				continue
			}
			changed = maskRealtimeAudio(value) || changed
		}
	case []any:
		for _, value := range x {
			changed = maskRealtimeAudio(value) || changed
		}
	}
	return changed
}

// RedactOpenAILive replaces the OpenAI account identifiers that a GPT-Live
// response.event envelope echoes in its nested Responses object: string values
// of event.response.user, prompt_cache_key and safety_identifier become
// "REDACTED". Other payloads are returned unchanged.
func RedactOpenAILive(_ websocket.MessageType, data []byte) []byte {
	v, err := decodeJSONObject(data)
	if err != nil {
		return data
	}
	m, _ := v.(map[string]any)
	if m["type"] != "response.event" {
		return data
	}
	event, _ := m["event"].(map[string]any)
	resp, _ := event["response"].(map[string]any)
	changed := false
	for _, k := range []string{"prompt_cache_key", "safety_identifier", "user"} {
		if s, ok := resp[k].(string); ok && s != "REDACTED" {
			resp[k] = "REDACTED"
			changed = true
		}
	}
	if !changed {
		return data
	}
	out, err := json.Marshal(v, internal.JSONMarshalOptions)
	if err != nil {
		return data
	}
	return out
}

// UpdatingRecordings reports whether the run re-records cassettes.
//
// Only RECORD=all replaces existing fixtures; RECORD=failure_only records the
// missing ones and replays the rest. Both leave -update-scoreboard as a pure
// scoreboard refresh.
func UpdatingRecordings() bool {
	return os.Getenv("RECORD") == "all"
}

func retainFailedRecording(fixture string) error {
	failed := failedRecordingPath(fixture)
	if err := os.Remove(failed); err != nil && !errors.Is(err, fs.ErrNotExist) {
		return fmt.Errorf("remove failed recording: %w", err)
	}
	if err := os.Rename(fixture, failed); err != nil && !errors.Is(err, fs.ErrNotExist) {
		return fmt.Errorf("retain failed recording: %w", err)
	}
	return nil
}
