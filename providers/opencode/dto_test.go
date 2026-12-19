// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the OpenCode tool payloads.

package opencode

import (
	"encoding/json/v2"
	"testing"

	"github.com/maruel/genai/acp"
)

func TestTaskToolMetadata(t *testing.T) {
	t.Parallel()

	// Task child session IDs and model decode from rawOutput metadata; no
	// recording reaches them. Minimized from a recorded OpenCode v1.18.31
	// session.
	raw := `{"sessionUpdate":"tool_call_update","toolCallId":"call_1","status":"completed","title":"Summarize the file","content":[{"type":"content","content":{"type":"text","text":"<task id=\"ses_child\" state=\"completed\">\n<task_result>\nDone.\n</task_result>\n</task>"}}],"rawOutput":{"output":"<task id=\"ses_child\" state=\"completed\">\n<task_result>\nDone.\n</task_result>\n</task>","metadata":{"parentSessionId":"ses_parent","sessionId":"ses_child","model":{"modelID":"big-pickle","providerID":"opencode"},"truncated":false}}}`
	var u acp.ToolCallUpdateUpdate
	if err := json.Unmarshal([]byte(raw), &u); err != nil {
		t.Fatal(err)
	}
	var out ToolRawOutput
	if err := json.Unmarshal(u.RawOutput, &out); err != nil {
		t.Fatal(err)
	}
	var m TaskToolMetadata
	if err := json.Unmarshal(out.Metadata, &m); err != nil {
		t.Fatal(err)
	}
	want := TaskToolMetadata{
		ParentSessionID: "ses_parent",
		SessionID:       "ses_child",
		Model:           ModelRef{ModelID: "big-pickle", ProviderID: "opencode"},
	}
	if m != want {
		t.Errorf("metadata = %#v\nwant %#v", m, want)
	}
}
