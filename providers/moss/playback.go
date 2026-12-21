// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Playback record of MOSS-Live WebRTC sessions: tells MOSS which speech the client played, from the client's receiver counters.

package moss

import (
	"context"
	"encoding/json/v2"
	"errors"
	"fmt"
	"slices"
	"sync"

	"github.com/maruel/genai"
	"github.com/maruel/genai/internal/realtime"
)

// maxScopes bounds the runs whose playback is open. MOSS speaks one run at a
// time; the bound only drops runs whose end never arrived.
const maxScopes = 16

// scope is one run's span of speech on the RTP clock of the connection, whose
// first sample is 0.
type scope struct {
	run  string
	turn string
	// start and end are -1 until MOSS reports them.
	start int64
	end   int64
	// stopped reports that MOSS stopped the run before start arrived.
	stopped bool
}

// playback is the server half of MOSS's playback protocol, which its browser
// SDK (@mossai/mosslive 0.2.0, sdk/webrtc/playback-rtc.js) runs beside the
// receiver.
//
// MOSS reports each run's span of samples on the rtc-ctl channel. The record
// answers each counter report with one position per open run on telemetry, and
// settles a run once on rtc-ctl: finished when the client played its last
// sample, stopped when MOSS stops it. MOSS sends about 1.8 s of speech past the
// last position, and stops a run about 15 s after the positions stop.
//
// A stop settles at once from the last report. MOSS waits about 0.5 s for it,
// less than a round trip that mutes the client first can take.
type playback struct {
	relay *realtime.Relay

	// mu also orders the writes.
	mu sync.Mutex
	// last is the latest report, nil before the first.
	last   *PlaybackCounters
	seq    int64
	scopes []scope
}

// report records the client's counters, then sends the position of each run
// and settles those that the client played to their end.
func (p *playback) report(ctx context.Context, r *genai.RealtimePlayback) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.last = new(PlaybackCounters(*r))
	for i := range p.scopes {
		s := &p.scopes[i]
		if s.start < 0 {
			continue
		}
		p.seq++
		if err := p.send(ctx, channelTelemetry, &PlaybackMessage{Action: PlaybackPosition, Data: PlaybackData{RunID: s.run, TurnID: s.turn, PlaybackCounters: p.last, Scoped: true, Seq: p.seq}}); err != nil {
			return err
		}
	}
	return p.finish(ctx)
}

// marker applies one rtc-ctl message from MOSS.
func (p *playback) marker(ctx context.Context, data []byte) error {
	var m PlaybackMarker
	if err := json.Unmarshal(data, &m); err != nil || m.Action == "" {
		return errors.New("invalid moss realtime playback marker")
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	switch m.Action {
	case PlaybackScopeStart:
		if m.Data.StartSample == nil {
			return errors.New("moss realtime playback scope omitted its start")
		}
		i := p.open(m.Data.RunID, m.Data.TurnID)
		p.scopes[i].start = *m.Data.StartSample
		if p.scopes[i].stopped {
			return p.settle(ctx, i, PlaybackStopped)
		}
	case PlaybackScopeEnd:
		if m.Data.EndSample == nil {
			return errors.New("moss realtime playback scope omitted its end")
		}
		if i := p.index(m.Data.RunID, m.Data.TurnID); i >= 0 {
			p.scopes[i].end = *m.Data.EndSample
			return p.finish(ctx)
		}
	default:
		// rtc.scope_gap and rtc.mute bound padding, which the positions count
		// as MOSS does. They ask nothing of a client that sent no mute_ack.
	}
	return nil
}

// stop settles a run that MOSS stopped.
func (p *playback) stop(ctx context.Context, run, turn string) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	i := p.open(run, turn)
	if p.scopes[i].start < 0 {
		// The channels are not ordered with each other.
		p.scopes[i].stopped = true
		return nil
	}
	return p.settle(ctx, i, PlaybackStopped)
}

// end forgets a run that MOSS ended.
func (p *playback) end(run, turn string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if i := p.index(run, turn); i >= 0 {
		p.scopes = slices.Delete(p.scopes, i, i+1)
	}
}

// finish settles each run whose last sample the client played.
func (p *playback) finish(ctx context.Context) error {
	if p.last == nil {
		return nil
	}
	for i := 0; i < len(p.scopes); {
		if s := &p.scopes[i]; s.end < 0 || p.last.played() < s.end {
			i++
			continue
		}
		if err := p.settle(ctx, i, PlaybackFinished); err != nil {
			return err
		}
	}
	return nil
}

// settle sends the final count of the run at index i and forgets it.
func (p *playback) settle(ctx context.Context, i int, kind PlaybackKind) error {
	s := p.scopes[i]
	p.scopes = slices.Delete(p.scopes, i, i+1)
	return p.send(ctx, channelRTC, &PlaybackMessage{Action: PlaybackSettle, Data: PlaybackData{
		RunID: s.run, TurnID: s.turn, PlaybackCounters: p.last, Kind: kind, Stopped: new(kind == PlaybackStopped), ConfirmedOnly: p.last == nil,
	}})
}

// index returns the index of a run, or -1.
func (p *playback) index(run, turn string) int {
	return slices.IndexFunc(p.scopes, func(s scope) bool { return s.run == run && s.turn == turn })
}

// open returns the index of a run, which it adds when it is new.
func (p *playback) open(run, turn string) int {
	if i := p.index(run, turn); i >= 0 {
		return i
	}
	if len(p.scopes) == maxScopes {
		p.scopes = slices.Delete(p.scopes, 0, 1)
	}
	p.scopes = append(p.scopes, scope{run: run, turn: turn, start: -1, end: -1})
	return len(p.scopes) - 1
}

func (p *playback) send(ctx context.Context, label string, m *PlaybackMessage) error {
	data, err := json.Marshal(m)
	if err != nil {
		return fmt.Errorf("encode moss realtime playback: %w", err)
	}
	return p.relay.WriteTo(ctx, label, data)
}
