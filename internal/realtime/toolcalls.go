// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Function call correlation shared by realtime sessions.

package realtime

import (
	"encoding/json/jsontext"
	"errors"

	"github.com/maruel/genai"
)

// ToolCalls correlates peer-supplied function calls with the caller's
// results. Calls are admitted one at a time into open batches, committed as a
// complete batch, then matched and consumed when the caller answers. It bounds
// pending and open calls to maxPending and remembered call IDs to maxHistory.
// The owner serializes access.
type ToolCalls struct {
	names   map[string]struct{}
	pending map[string]pendingTool
	// history prevents replayed call IDs from executing twice. Sessions are
	// bounded; reconnecting is caller policy, never implicit replay.
	history map[string]struct{}
	// open counts admitted calls of batches not yet committed or discarded.
	open       int
	maxPending int
	maxHistory int
}

// NewToolCalls accepts calls to the declared tool names.
func NewToolCalls(names []string, maxPending, maxHistory int) ToolCalls {
	c := ToolCalls{pending: map[string]pendingTool{}, history: map[string]struct{}{}, maxPending: maxPending, maxHistory: maxHistory}
	c.SetNames(names)
	return c
}

// SetNames replaces the declared tool names.
func (c *ToolCalls) SetNames(names []string) {
	c.names = make(map[string]struct{}, len(names))
	for _, n := range names {
		c.names[n] = struct{}{}
	}
}

// Admit validates one call against batch, the open batch it joins, and
// returns it.
func (c *ToolCalls) Admit(batch []genai.ToolCall, id, name, args string) (genai.ToolCall, error) {
	if len(c.pending)+c.open >= c.maxPending || len(c.history)+c.open >= c.maxHistory {
		return genai.ToolCall{}, errors.New("realtime tool correlation limit reached")
	}
	if id == "" || len(id) > 256 || name == "" || !jsontext.Value(args).IsValid() {
		return genai.ToolCall{}, errors.New("invalid realtime function call")
	}
	if _, ok := c.names[name]; !ok {
		return genai.ToolCall{}, errors.New("realtime function call names an undeclared tool")
	}
	if _, ok := c.history[id]; ok {
		return genai.ToolCall{}, errors.New("realtime function call repeats an ID")
	}
	for i := range batch {
		if batch[i].ID == id {
			return genai.ToolCall{}, errors.New("realtime function call repeats an ID")
		}
	}
	c.open++
	return genai.ToolCall{ID: id, Name: name, Arguments: args}, nil
}

// Commit makes an open batch pending under responseID.
func (c *ToolCalls) Commit(batch []genai.ToolCall, responseID string) {
	c.open -= len(batch)
	for i := range batch {
		c.pending[batch[i].ID] = pendingTool{index: i, name: batch[i].Name, responseID: responseID}
		c.history[batch[i].ID] = struct{}{}
	}
}

// Discard drops an open batch that never authorizes its calls.
func (c *ToolCalls) Discard(batch []genai.ToolCall) {
	c.open -= len(batch)
}

// Match requires results to answer exactly one pending batch and returns each
// result's position in that batch.
func (c *ToolCalls) Match(results []genai.ToolCallResult) ([]int, error) {
	order := make([]int, len(results))
	var batch string
	for i := range results {
		r := &results[i]
		p, ok := c.pending[r.ID]
		if !ok || p.name != r.Name {
			return nil, errors.New("realtime tool result does not match a pending call")
		}
		if i != 0 && batch != p.responseID {
			return nil, errors.New("realtime tool results must complete one response batch")
		}
		batch = p.responseID
		order[i] = p.index
	}
	n := 0
	for _, p := range c.pending {
		if p.responseID == batch {
			n++
		}
	}
	if n != len(results) {
		return nil, errors.New("realtime tool results must complete one response batch")
	}
	return order, nil
}

// Consume forgets answered calls.
func (c *ToolCalls) Consume(results []genai.ToolCallResult) {
	for i := range results {
		delete(c.pending, results[i].ID)
	}
}

type pendingTool struct {
	index      int
	name       string
	responseID string
}

// Pending reports the number of calls awaiting a result.
func (c *ToolCalls) Pending() int {
	return len(c.pending)
}

// Declared reports whether any tool name is declared.
func (c *ToolCalls) Declared() bool {
	return len(c.names) != 0
}

// Called reports whether a call was ever committed.
func (c *ToolCalls) Called() bool {
	return len(c.history) != 0
}
