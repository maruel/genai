// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Function call correlation shared by the realtime and Live sessions.

package openaibase

import (
	"encoding/json/jsontext"
	"errors"

	"github.com/maruel/genai"
)

// toolCalls correlates peer-supplied function calls with the caller's
// results. Calls are admitted one at a time into open batches, committed as a
// complete batch, then matched and consumed when the caller answers. It bounds
// pending and open calls to maxTools and remembered call IDs to
// maxToolHistory. The owner serializes access.
type toolCalls struct {
	names   map[string]struct{}
	pending map[string]pendingTool
	// history prevents replayed call IDs from executing twice. Sessions are
	// bounded; reconnecting is caller policy, never implicit replay.
	history map[string]struct{}
	// open counts admitted calls of batches not yet committed or discarded.
	open int
}

func newToolCalls(names []string) toolCalls {
	c := toolCalls{pending: map[string]pendingTool{}, history: map[string]struct{}{}}
	c.setNames(names)
	return c
}

// setNames replaces the declared tool names.
func (c *toolCalls) setNames(names []string) {
	c.names = make(map[string]struct{}, len(names))
	for _, n := range names {
		c.names[n] = struct{}{}
	}
}

// admit validates one call against batch, the open batch it joins, and
// returns it.
func (c *toolCalls) admit(batch []genai.ToolCall, id, name, args string) (genai.ToolCall, error) {
	if len(c.pending)+c.open >= maxTools || len(c.history)+c.open >= maxToolHistory {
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

// commit makes an open batch pending under responseID.
func (c *toolCalls) commit(batch []genai.ToolCall, responseID string) {
	c.open -= len(batch)
	for i := range batch {
		c.pending[batch[i].ID] = pendingTool{index: i, name: batch[i].Name, responseID: responseID}
		c.history[batch[i].ID] = struct{}{}
	}
}

// discard drops an open batch that never authorizes its calls.
func (c *toolCalls) discard(batch []genai.ToolCall) {
	c.open -= len(batch)
}

// match requires results to answer exactly one pending batch and returns each
// result's position in that batch.
func (c *toolCalls) match(results []genai.ToolCallResult) ([]int, error) {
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

// consume forgets answered calls.
func (c *toolCalls) consume(results []genai.ToolCallResult) {
	for i := range results {
		delete(c.pending, results[i].ID)
	}
}

type pendingTool struct {
	index      int
	name       string
	responseID string
}
