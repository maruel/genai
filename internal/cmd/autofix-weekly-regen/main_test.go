// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// tests for commit message extraction from the agent's reply

package main

import (
	"strings"
	"testing"
)

func TestCommitMessage(t *testing.T) {
	t.Parallel()

	t.Run("valid", func(t *testing.T) {
		t.Parallel()

		// The agent can quote the format before its final answer.
		reply := "I will use\n<commit-message>\nDraft\n</commit-message>\nDone.\n\n<commit-message>\nDecode foo\n\nThe API added foo.\n</commit-message>\n"
		got, err := commitMessage(reply)
		if err != nil {
			t.Fatal(err)
		}
		if want := "Decode foo\n\nThe API added foo.\n"; got != want {
			t.Fatalf("got %q, want %q", got, want)
		}
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()

		for name, reply := range map[string]string{
			"missing":      "All tests pass.",
			"unterminated": "<commit-message>\nDecode foo\n",
			"empty":        "<commit-message>\n\n</commit-message>",
			"long subject": "<commit-message>\n" + strings.Repeat("a", 121) + "\n</commit-message>",
			"no separator": "<commit-message>\nDecode foo\nbody\n</commit-message>",
		} {
			t.Run(name, func(t *testing.T) {
				t.Parallel()

				if got, err := commitMessage(reply); err == nil {
					t.Fatalf("got %q", got)
				}
			})
		}
	})
}

func TestRedact(t *testing.T) {
	t.Setenv("GROQ_API_KEY", "gsk-value")
	if got := redact("key gsk-value."); got != "key [redacted]." {
		t.Fatal(got)
	}
}
