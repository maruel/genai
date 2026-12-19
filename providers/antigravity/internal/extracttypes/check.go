// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Comparison of the agy tool argument structs with the genai tool inputs.

package main

import (
	"fmt"
	"io"
	"maps"
	"reflect"
	"regexp"
	"slices"
	"strings"

	"github.com/maruel/genai/internal/wirecheck"
	"github.com/maruel/genai/providers/antigravity"
)

// toolArgs lists, per tool, the package tools argument structs whose
// variants agy may send. agy picks a variant from its configuration, such as
// sandboxing or multi-agent mode, so a genai input is their union.
var toolArgs = map[string][]string{
	antigravity.ToolCallMCPTool:     {"callMcpToolArgs"},
	antigravity.ToolEditFile:        {"editFileArgsWithArtifact", "parallelEditFileArgsWithArtifact", "singleEditFileArgsWithArtifact"},
	antigravity.ToolInvokeSubagent:  {"invokeSubagentArgs"},
	antigravity.ToolListResources:   {"ListResourcesArgs", "listResourcesArgs"},
	antigravity.ToolManageSubagents: {"manageSubagentsArgs", "manageSubagentsMultiAgentArgs"},
	antigravity.ToolManageTask:      {"manageTaskArgs"},
	antigravity.ToolReadFile:        {"multimodalReadFileArgs", "readFileArgs"},
	antigravity.ToolRunCommand:      {"asyncRunCommandArgs", "asyncRunCommandWithSandboxArgs"},
	antigravity.ToolSearchWeb:       {"searchWebArgs"},
	antigravity.ToolSendMessage:     {"sendMessageArgs", "sendMessageMultiAgentArgs"},
	antigravity.ToolUpdateSteps:     {"updateStepsArgs"},
	antigravity.ToolWriteFile:       {"writeFileArgsWithArtifact"},
}

// check reports each difference between the tool argument structs and
// antigravity.NewToolInput. agy adds toolSummary outside the structs.
func check(path string, w io.Writer) (int, error) {
	m, err := load(path)
	if err != nil {
		return 0, err
	}
	all, err := m.walk()
	if err != nil {
		return 0, err
	}
	byName := map[string][]rtype{}
	for _, t := range m.structs(all, regexp.MustCompile(`^tools\.`)) {
		name := strings.TrimPrefix(t.str, "tools.")
		byName[name] = append(byName[name], t)
	}
	n := 0
	for _, tool := range slices.Sorted(maps.Keys(toolArgs)) {
		want := wirecheck.Object{}
		for _, s := range toolArgs[tool] {
			if len(byName[s]) == 0 {
				return n, fmt.Errorf("%s: struct tools.%s not found; update toolArgs", tool, s)
			}
			for _, t := range byName[s] {
				want.Merge(m.object(t, 0))
			}
		}
		in := antigravity.NewToolInput(tool)
		if in == nil {
			return n, fmt.Errorf("%s: antigravity.NewToolInput returns nil", tool)
		}
		for _, d := range wirecheck.Diff(want, reflect.TypeOf(in), "toolSummary") {
			n++
			if _, err := fmt.Fprintf(w, "%s %T: %s\n", tool, in, d); err != nil {
				return n, err
			}
		}
	}
	return n, nil
}
