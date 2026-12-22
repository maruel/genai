// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// scoreboard CLI list view: models, modalities, functionality, realtime capabilities

// Command scoreboard provides a list of available models.

package main

import (
	"context"
	"fmt"
	"io"
	"maps"
	"slices"
	"strconv"
	"strings"

	"github.com/maruel/genai"
	"github.com/maruel/genai/providers"
	"github.com/maruel/genai/scoreboard"
)

func printList(ctx context.Context, w io.Writer) error {
	all := maps.Clone(providers.All)
	for _, name := range slices.Sorted(maps.Keys(all)) {
		_, _ = fmt.Fprintf(w, "- %s\n", name)
		c, err := all[name].Factory(ctx)
		// The function can return an error and still return a client when no API key was found. It's okay here
		// because we won't use the service provider.
		if c == nil {
			_, _ = fmt.Fprintf(w, "ignoring provider %s: %v\n", name, err)
			continue
		}
		async := ""
		if c.Capabilities().GenAsync {
			async = "✅batch "
		}
		sb := c.Scoreboard()
		for i := range sb.Chat {
			r := &sb.Chat[i]
			_, _ = fmt.Fprintf(w, "  - %s\n", modelList(r.Base().Models))
			if r.Reason {
				_, _ = fmt.Fprintf(w, "    thinking: enabled\n")
			}
			printModalities(w, r.In, r.Out)
			chat, stream := "", ""
			if r.GenSync != nil {
				chat = functionality(r.GenSync)
			}
			if r.GenStream != nil {
				stream = functionality(r.GenStream)
			}
			if chat == stream {
				if chat != "" {
					_, _ = fmt.Fprintf(w, "    features: %s%s\n", async, chat)
				}
			} else {
				if chat != "" {
					_, _ = fmt.Fprintf(w, "    buffered: %s%s\n", async, chat)
				}
				if stream != "" {
					_, _ = fmt.Fprintf(w, "    streamed: %s%s\n", async, stream)
				}
			}
		}
		for i := range sb.Embed {
			r := &sb.Embed[i]
			_, _ = fmt.Fprintf(w, "  - %s\n", modelList(r.Models))
			if f := r.Embed; f != nil {
				_, _ = fmt.Fprintf(w, "    Embed: usage=%s\n", f.ReportTokenUsage)
			}
			printModalities(w, r.In, r.Outputs())
		}
		for i := range sb.SystemOne {
			r := &sb.SystemOne[i]
			_, _ = fmt.Fprintf(w, "  - %s\n", modelList(r.Models))
			if f := r.SystemOne; f != nil {
				_, _ = fmt.Fprintf(w, "    SystemOne: noul=%t choice=%t score=%t object=%t array=%t usage=%s\n", f.Noul, f.Choice, f.Score, f.Object, f.Array, f.ReportTokenUsage)
			}
			printModalities(w, r.In, r.Out)
		}
		for i := range sb.Realtime {
			r := &sb.Realtime[i]
			_, _ = fmt.Fprintf(w, "  - %s\n", modelList(r.Models))
			if r.Reason {
				_, _ = fmt.Fprintf(w, "    thinking: enabled\n")
			}
			if f := r.Realtime; f != nil {
				_, _ = fmt.Fprintf(w, "    Realtime: input=%dHz output=%dHz%s%s\n", f.InputSampleRate, f.OutputSampleRate, otherOutputRates(f.OutputSampleRates), realtimeCapabilities(f))
			}
			printModalities(w, r.In, r.Out)
		}
	}
	return nil
}

// modelList renders up to three model names.
func modelList(m []string) string {
	if len(m) > 3 {
		m = append(slices.Clone(m[:3]), "...")
	}
	return strings.Join(m, ", ")
}

// printModalities writes the in and out modalities of a row.
func printModalities(w io.Writer, in, out map[genai.Modality]scoreboard.ModalCapability) {
	if isTextOnly(in) && isTextOnly(out) {
		_, _ = fmt.Fprintf(w, "    in/out:   text only\n")
		return
	}
	_, _ = fmt.Fprintf(w, "    in/out:   ⇒ %s%s / %s%s ⇒\n", modalityMapToString(in), getDeliveryConstraints(in), modalityMapToString(out), getDeliveryConstraints(out))
}

// modalityMapToString converts a modality capability map to a readable string.
func modalityMapToString(m map[genai.Modality]scoreboard.ModalCapability) string {
	if len(m) == 0 {
		return ""
	}
	var modalities []string
	for modality := range m {
		modalities = append(modalities, string(modality))
	}
	slices.Sort(modalities)
	return strings.Join(modalities, ", ")
}

// isTextOnly checks if a modality map contains only text.
func isTextOnly(m map[genai.Modality]scoreboard.ModalCapability) bool {
	return len(m) == 1 && m[genai.ModalityText].Inline
}

// realtimeCapabilities returns the accepted realtime operations, prefixed with a
// space when any are set.
func realtimeCapabilities(f *scoreboard.RealtimeFunctionality) string {
	var items []string
	if f.CancelResponse {
		items = append(items, "cancelResponse")
	}
	switch f.Tools {
	case scoreboard.True:
		items = append(items, "tools")
	case scoreboard.Flaky:
		items = append(items, "tools=flaky")
	case scoreboard.False:
	}
	if f.AsyncTools {
		items = append(items, "asyncTools")
	}
	if f.InputTranscript != scoreboard.InputTranscriptNone {
		s := "inputTranscript=" + string(f.InputTranscript)
		if f.InputTranscriptUsage {
			s += "+usage"
		}
		items = append(items, s)
	}
	if len(items) == 0 {
		return ""
	}
	return " " + strings.Join(items, " ")
}

func functionality(f *scoreboard.Functionality) string {
	var items []string
	if f.JSON {
		items = append(items, "✅json")
	}
	if f.JSONSchema.Object != scoreboard.False {
		items = append(items, "✅jsonschema")
	}
	if f.JSONSchema.Array != scoreboard.False {
		items = append(items, "✅jsonschemaarray")
	}
	if f.Tools != scoreboard.False {
		s := "✅tools"
		if f.OutOfOrder != nil && *f.OutOfOrder == scoreboard.True {
			s += "🔀"
		}
		items = append(items, s)
	}
	flakyTool := f.Tools == scoreboard.Flaky

	if flakyTool {
		items = append(items, "💔flaky tool")
	} else if f.ToolsBiased == scoreboard.True && f.ToolsIndecisive == scoreboard.False {
		// Flaky is okay.
		items = append(items, "💔biased tool")
	}
	if f.ReportTokenUsage == scoreboard.Flaky {
		items = append(items, "💨usage")
	} else if f.ReportTokenUsage != scoreboard.True {
		items = append(items, "💔usage")
	}
	if f.ReportFinishReason == scoreboard.Flaky {
		items = append(items, "💨finishreason")
	} else if f.ReportFinishReason != scoreboard.True {
		items = append(items, "💔finishreason")
	}
	if !f.StopSequence {
		items = append(items, "💔stopsequence")
	}
	return strings.Join(items, " ")
}

// getDeliveryConstraints analyzes modality capabilities to determine delivery constraints.
func getDeliveryConstraints(capabilities map[genai.Modality]scoreboard.ModalCapability) string {
	if len(capabilities) == 0 || isTextOnly(capabilities) {
		return ""
	}

	// Check if all non-text modalities have the same delivery constraints
	allInlineOnly := true
	allURLOnly := true
	hasBoth := false

	for modality, capability := range capabilities {
		if modality == genai.ModalityText {
			continue
		}
		switch {
		case capability.Inline && capability.URL:
			hasBoth = true
			allInlineOnly = false
			allURLOnly = false
		case capability.Inline:
			allURLOnly = false
		case capability.URL:
			allInlineOnly = false
		}
	}

	switch {
	case hasBoth:
		return ""
	case allInlineOnly:
		return " (inline only)"
	case allURLOnly:
		return " (url only)"
	}
	return ""
}

// otherOutputRates formats the other accepted output rates, such as
// " (16000Hz, 48000Hz)", or nothing.
func otherOutputRates(rates []int) string {
	if len(rates) == 0 {
		return ""
	}
	s := make([]string, len(rates))
	for i, r := range rates {
		s[i] = strconv.Itoa(r) + "Hz"
	}
	return " (" + strings.Join(s, ", ") + ")"
}
