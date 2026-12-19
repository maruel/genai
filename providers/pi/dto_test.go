// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the Pi wire types.

package pi

import (
	"encoding/json/v2"
	"reflect"
	"testing"
)

func TestToolExecResult(t *testing.T) {
	t.Parallel()

	t.Run("unmarshal_end_event", func(t *testing.T) {
		t.Parallel()

		raw := `{"type":"tool_execution_end","toolCallId":"call_1","toolName":"read","result":{"content":[{"type":"text","text":"# README\nHello"}],"isError":true,"details":{"source":"tool"}},"isError":true}`
		var ev ToolExecEndEvent
		if err := json.Unmarshal([]byte(raw), &ev); err != nil {
			t.Fatal(err)
		}
		if got := ev.Result.Text(); got != "# README\nHello" {
			t.Errorf("Result.Text() = %q", got)
		}
		if !ev.IsError || !ev.Result.IsError || string(ev.Result.Details) != `{"source":"tool"}` {
			t.Errorf("result = %#v, want error details", ev.Result)
		}
	})
}

func TestSubagentDetails(t *testing.T) {
	t.Parallel()

	// Child model and thinking level decode from subagent and subagent_wait
	// details; no recording reaches them. Payloads minimized from recorded
	// pi-subagents v0.90.0 sessions.
	t.Run("subagent_end", func(t *testing.T) {
		t.Parallel()

		raw := `{"type":"tool_execution_end","toolCallId":"call_1","toolName":"subagent","result":{"content":[{"type":"text","text":"Done."}],"details":{"mode":"single","runId":"run-1","results":[{"index":0,"agent":"worker","task":"Fix the bug.","exitCode":0,"outputState":"present","finalOutput":"Done.","usage":{"input":10,"output":5,"cacheRead":0,"cacheWrite":0,"cost":0,"turns":1},"model":"deepseek/deepseek-flash:high","thinking":"high"}]}},"isError":false}`
		var ev ToolExecEndEvent
		if err := json.Unmarshal([]byte(raw), &ev); err != nil {
			t.Fatal(err)
		}
		var d SubagentDetails
		if err := json.Unmarshal(ev.Result.Details, &d); err != nil {
			t.Fatal(err)
		}
		want := SubagentDetails{
			Mode:  SubagentRunSingle,
			RunID: "run-1",
			Results: []SubagentResult{{
				Agent:       "worker",
				Model:       "deepseek/deepseek-flash:high",
				Thinking:    ThinkingHigh,
				FinalOutput: "Done.",
				OutputState: SubagentOutputPresent,
			}},
		}
		if !reflect.DeepEqual(d, want) {
			t.Errorf("details = %#v\nwant %#v", d, want)
		}
	})

	t.Run("subagent_wait_end", func(t *testing.T) {
		t.Parallel()

		raw := `{"type":"tool_execution_end","toolCallId":"call_2","toolName":"subagent_wait","result":{"content":[{"type":"text","text":"Run run-2 completed."}],"details":{"mode":"management","results":[],"completions":[{"runId":"run-2","agent":"reviewer","mode":"single","state":"complete","success":true,"results":[{"agent":"reviewer","success":true,"outputState":"present","model":"deepseek/deepseek-flash:high","artifactPaths":{"outputPath":"/tmp/run-2_reviewer_output.md"}}],"archivePath":"/tmp/run-2.json"}]}},"isError":false}`
		var ev ToolExecEndEvent
		if err := json.Unmarshal([]byte(raw), &ev); err != nil {
			t.Fatal(err)
		}
		var d SubagentDetails
		if err := json.Unmarshal(ev.Result.Details, &d); err != nil {
			t.Fatal(err)
		}
		ok := true
		want := SubagentDetails{
			Mode:    SubagentRunManagement,
			Results: []SubagentResult{},
			Completions: []SubagentWaitCompletion{{
				RunID:   "run-2",
				Agent:   "reviewer",
				Mode:    SubagentRunSingle,
				State:   SubagentRunComplete,
				Success: &ok,
				Results: []SubagentWaitChildRun{{
					Agent:         "reviewer",
					Success:       &ok,
					Model:         "deepseek/deepseek-flash:high",
					OutputState:   SubagentOutputPresent,
					ArtifactPaths: &SubagentArtifactPaths{OutputPath: "/tmp/run-2_reviewer_output.md"},
				}},
			}},
		}
		if !reflect.DeepEqual(d, want) {
			t.Errorf("details = %#v\nwant %#v", d, want)
		}
	})
}
