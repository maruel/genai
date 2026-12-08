// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Shared test case definitions.

package internaltest

import (
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/scoreboard"
	"github.com/maruel/genai/smoke"
)

// ProviderError defines a test case for provider errors.
type ProviderError struct {
	Name         string
	Opts         []genai.ProviderOption
	ErrGenSync   string
	ErrGenStream string
	ErrListModel string
}

// TestClientProviderErrors tests that the provider returns the expected error.
func TestClientProviderErrors(t *testing.T, getClient func(t *testing.T, opts ...genai.ProviderOption) (genai.Provider, error), lines []ProviderError) {
	for _, line := range lines {
		t.Run(line.Name, func(t *testing.T) {
			if _, err := getClient(t, line.Opts...); line.ErrGenSync != "" || line.ErrGenStream != "" || line.ErrListModel != "" {
				if err != nil {
					// It failed but it was not expected.
					switch {
					case line.ErrGenSync != "":
						t.Fatalf("ErrGenSync: want %q, got %q", line.ErrGenSync, err)
					case line.ErrGenStream != "":
						t.Fatalf("ErrGenStream: want %q, got %q", line.ErrGenStream, err)
					case line.ErrListModel != "":
						t.Fatalf("ErrListModel: want %q, got %q", line.ErrListModel, err)
					}
				}
			} else if err != nil {
				t.Fatal(err)
			}

			msgs := genai.Messages{genai.NewTextMessage("Tell a short joke.")}
			t.Run("GenSync", func(t *testing.T) {
				c, err := getClient(t, line.Opts...)
				if err != nil {
					if err.Error() == line.ErrGenSync {
						return
					}
					t.Fatal(err)
				}
				if _, err = c.GenSync(t.Context(), msgs); line.ErrGenSync == "" {
					if _, ok := errors.AsType[*base.ErrNotSupported](err); !ok {
						t.Fatal("expected unsupported")
					}
				} else {
					if err == nil {
						t.Fatal("expected error")
					} else if _, ok := errors.AsType[*base.ErrNotSupported](err); ok {
						t.Fatal("should not be structured")
					} else if got := err.Error(); got != line.ErrGenSync {
						t.Fatalf("Unexpected error.\nwant: %q\ngot : %q", line.ErrGenSync, got)
					}
				}
			})
			t.Run("GenStream", func(t *testing.T) {
				c, err := getClient(t, line.Opts...)
				if err != nil {
					if err.Error() == line.ErrGenStream {
						return
					}
					t.Fatal(err)
				}

				fragments, finish := c.GenStream(t.Context(), msgs)
				for range fragments {
				}
				if _, err = finish(); line.ErrGenStream == "" {
					if _, ok := errors.AsType[*base.ErrNotSupported](err); !ok {
						t.Fatal("expected unsupported")
					}
				} else {
					if err == nil {
						t.Fatal("expected error")
					} else if _, ok := errors.AsType[*base.ErrNotSupported](err); ok {
						t.Fatal("should not be structured")
					} else if got := err.Error(); got != line.ErrGenStream {
						t.Fatalf("Unexpected error.\nwant: %q\ngot : %q", line.ErrGenStream, got)
					}
				}
			})
			if line.ErrListModel != "" {
				t.Run("ListModels", func(t *testing.T) {
					c, err := getClient(t, line.Opts...)
					if err != nil {
						if err.Error() == line.ErrListModel {
							return
						}
						t.Fatal(err)
					}
					_, err = c.ListModels(t.Context())
					if _, ok := errors.AsType[*base.ErrNotSupported](err); ok {
						if line.ErrListModel != "" {
							t.Fatal("expected error")
						}
					} else if got := err.Error(); got != line.ErrListModel {
						t.Fatalf("Unexpected error.\nwant: %q\ngot : %q", line.ErrListModel, got)
					}
				})
			}
		})
	}
}

// TestCapabilities tests that declared provider capabilities match actual behavior.
//
// For each capability (Realtime, Embed, SystemOne, GenAsync, Caching):
// - If declared as true, calling the method should not return ErrNotSupported
// - If declared as false, calling the method should return ErrNotSupported.
func TestCapabilities(t *testing.T, c genai.Provider) {
	t.Run("Realtime", func(t *testing.T) {
		// A nil option must fail before network effects. Implementations validate
		// options, while unsupported providers return the standard fallback.
		s, err := c.ConnectRealtime(t.Context(), nil)
		if s != nil {
			if closeErr := s.Close(); closeErr != nil {
				t.Error(closeErr)
			}
			t.Fatal("nil realtime option returned a session")
		}
		_, unsupported := errors.AsType[*base.ErrNotSupported](err)
		if err == nil || unsupported == c.Capabilities().Realtime {
			t.Errorf("Realtime capability %t does not match error: %v", c.Capabilities().Realtime, err)
		}
	})
	caps := c.Capabilities()
	t.Run("Embed", func(t *testing.T) {
		out, err := c.Embed(t.Context(), &genai.EmbeddingRequest{})
		if out != nil || err == nil {
			t.Fatal("empty embedding request must fail without a response")
		}
		_, unsupported := errors.AsType[*base.ErrNotSupported](err)
		if unsupported == caps.Embed {
			t.Errorf("Embed capability %t does not match error: %v", caps.Embed, err)
		}
	})
	t.Run("SystemOne", func(t *testing.T) {
		out, err := c.SystemOne(t.Context(), &genai.SystemOneRequest{})
		if out != nil || err == nil {
			t.Fatal("empty decision request must fail without a response")
		}
		_, unsupported := errors.AsType[*base.ErrNotSupported](err)
		if unsupported == caps.SystemOne {
			t.Errorf("SystemOne capability %t does not match error: %v", caps.SystemOne, err)
		}
	})
	msgs := genai.Messages{genai.NewTextMessage("test")}
	t.Run("GenAsync", func(t *testing.T) {
		if _, err := c.GenAsync(t.Context(), msgs); caps.GenAsync {
			if _, ok := errors.AsType[*base.ErrNotSupported](err); ok {
				t.Error("GenAsync capability declared but returned ErrNotSupported")
			}
		} else {
			if _, ok := errors.AsType[*base.ErrNotSupported](err); !ok {
				t.Errorf("GenAsync should return ErrNotSupported, got %T: %v", err, err)
			}
		}
	})

	t.Run("Caching", func(t *testing.T) {
		if _, err := c.CacheAddRequest(t.Context(), msgs, "test", "test", time.Hour); caps.Caching {
			if _, ok := errors.AsType[*base.ErrNotSupported](err); ok {
				t.Error("Caching capability declared but CacheAddRequest returned ErrNotSupported")
			}
		} else {
			if _, ok := errors.AsType[*base.ErrNotSupported](err); !ok {
				t.Errorf("CacheAddRequest should return ErrNotSupported, got %T: %v", err, err)
			}
		}
	})
}

// TestCapabilitiesGenAsync tests GenAsync capability.
//
// Returns the job ID from GenAsync, which can be used to poll for the result.
func TestCapabilitiesGenAsync(t *testing.T, c genai.Provider, msgs ...genai.Message) genai.Job {
	if caps := c.Capabilities(); !caps.GenAsync {
		t.Fatal("GenAsync capability not declared")
	}
	if len(msgs) == 0 {
		if slices.Contains(c.OutputModalities(), genai.ModalityImage) {
			msgs = genai.Messages{genai.NewTextMessage(smoke.ContentsImage)}
		} else {
			msgs = genai.Messages{genai.NewTextMessage("test")}
		}
	}
	id, err := c.GenAsync(t.Context(), msgs)
	if _, ok := errors.AsType[*base.ErrNotSupported](err); ok {
		t.Error("GenAsync capability declared but returned ErrNotSupported")
	} else if err != nil {
		t.Errorf("GenAsync returned error: %v", err)
	}
	return id
}

// TestCapabilitiesCaching tests Caching capability.
func TestCapabilitiesCaching(t *testing.T, c genai.Provider, msgs ...genai.Message) {
	if caps := c.Capabilities(); !caps.Caching {
		t.Fatal("Caching capability not declared")
	}
	if len(msgs) == 0 {
		msgs = genai.Messages{genai.NewTextMessage("test")}
	}
	_, err := c.CacheAddRequest(t.Context(), msgs, "", "test", time.Hour)
	if _, ok := errors.AsType[*base.ErrNotSupported](err); ok {
		t.Error("Caching capability declared but CacheAddRequest returned ErrNotSupported")
	} else if err != nil {
		t.Errorf("CacheAddRequest returned error: %v", err)
	}
}

// TestPreferredModels tests that the provider returns the expected model ID
// for each tier (SOTA/Good/Cheap) per output modality.
//
// The test data is automatically extracted from the provider's scoreboard.
// The newProvider function should create a provider instance with the given
// model tier and output modality.
func TestPreferredModels(t *testing.T, newProvider func(t *testing.T, model string, modality genai.Modality) (genai.Provider, error)) {
	data := loadPreferredModelsFromScoreboard(t, newProvider)
	for _, tc := range data {
		t.Run(string(tc.Tier), func(t *testing.T) {
			t.Run(string(tc.Modality)+"-"+string(tc.Tier), func(t *testing.T) {
				c, err := newProvider(t, string(tc.Tier), tc.Modality)
				if err != nil {
					t.Fatal(err)
				}
				if got := c.ModelID(); got != tc.Want {
					t.Fatalf(
						"preferred %s model selection for %s changed: got %q, want %q\n"+
							"to accept this selection, move the %s tier in the provider scoreboard from %q to %q; otherwise correct the provider selection logic to retain %q",
						tc.Tier, tc.Modality, got, tc.Want, tc.Tier, tc.Want, got, tc.Want)
				}
			})
		})
	}
}

// preferredModelTest defines a test case for preferred model selection.
type preferredModelTest struct {
	Modality genai.Modality
	Tier     genai.ProviderOptionModel // genai.ModelSOTA, genai.ModelGood, or genai.ModelCheap
	Want     string                    // Expected model ID
}

// loadPreferredModelsFromScoreboard extracts the preferred model test data
// (SOTA/Good/Cheap per output modality) from the provider's scoreboard.
func loadPreferredModelsFromScoreboard(t *testing.T, newProvider func(t *testing.T, model string, modality genai.Modality) (genai.Provider, error)) []preferredModelTest {
	// Create a provider instance without a model just to read the scoreboard.
	var provider genai.Provider
	var err error
	for _, m := range []genai.Modality{genai.ModalityText, genai.ModalityImage, genai.ModalityDecision} {
		provider, err = newProvider(t, "", m)
		if err == nil {
			break
		}
	}
	if err != nil {
		t.Fatalf("failed to create provider for scoreboard reading: %v", err)
	}
	score := provider.Scoreboard()
	var tests []preferredModelTest
	// Every section can mark a preferred model, so the scan covers each one.
	for i := range score.Chat {
		addPreferredTests(&tests, &score.Chat[i].Row, score.Chat[i].Outputs())
	}
	for i := range score.Embed {
		addPreferredTests(&tests, &score.Embed[i].Row, score.Embed[i].Outputs())
	}
	for i := range score.SystemOne {
		addPreferredTests(&tests, &score.SystemOne[i].Row, score.SystemOne[i].Outputs())
	}
	for i := range score.Realtime {
		addPreferredTests(&tests, &score.Realtime[i].Row, score.Realtime[i].Outputs())
	}
	if len(tests) == 0 {
		t.Fatal("no preferred models found in scoreboard")
	}
	return tests
}

// addPreferredTests appends one test per output modality for each tier the row marks.
func addPreferredTests(tests *[]preferredModelTest, r *scoreboard.Row, out map[scoreboard.Modality]scoreboard.ModalCapability) {
	for modality := range out {
		if r.SOTA {
			*tests = append(*tests, preferredModelTest{Modality: modality, Tier: genai.ModelSOTA, Want: r.Models[0]})
		}
		if r.Good {
			*tests = append(*tests, preferredModelTest{Modality: modality, Tier: genai.ModelGood, Want: r.Models[0]})
		}
		if r.Cheap {
			*tests = append(*tests, preferredModelTest{Modality: modality, Tier: genai.ModelCheap, Want: r.Models[0]})
		}
	}
}

// TestToolError sends a failed tool call back as an error result and checks
// the model reports the failure.
func TestToolError(t *testing.T, newProvider func(t *testing.T) genai.Provider) {
	type item struct {
		ID int `json:"id"`
	}
	tools := genai.GenOptionTools{
		Tools: []genai.ToolDef{{
			Name:        "check_stock",
			Description: "Return the number of units in stock for an item.",
			Callback: func(_ context.Context, _ *item) (string, error) {
				return "", errors.New("inventory database unavailable")
			},
		}},
	}
	c := newProvider(t)
	msgs := make(genai.Messages, 0, 3)
	msgs = append(msgs, genai.NewTextMessage("How many units of item 42 are in stock? Use check_stock."))
	res, err := c.GenSync(t.Context(), msgs, &tools)
	if err != nil {
		t.Fatal(err)
	}
	results, err := res.DoToolCalls(t.Context(), tools.Tools)
	if err != nil {
		t.Fatal(err)
	}
	if len(results.ToolCallResults) == 0 || !results.ToolCallResults[0].IsError {
		t.Fatalf("results = %+v", results)
	}
	msgs = append(msgs, res.Message, results)
	if res, err = c.GenSync(t.Context(), msgs, &tools); err != nil {
		t.Fatal(err)
	}
	if got := res.String(); !regexp.MustCompile(`(?i)unavailable|error|fail|unable|down`).MatchString(got) {
		t.Errorf("expected the reply to report the failure, got: %q", got)
	}
}

// TestTextOutputDocInput tests that text output models correctly support Doc as input.
//
// It verifies that the model can find and reference text from an attached document.
// This test does not check for citations, just that the document was correctly passed to the model.
func TestTextOutputDocInput(t *testing.T, newProvider func(t *testing.T) genai.Provider) {
	if !slices.Contains(newProvider(t).OutputModalities(), genai.ModalityText) {
		t.Skip("skipping test for non-text output model")
	}
	t.Run("Quackiland", func(t *testing.T) {
		// Create a test similar to the Quakiland question in smoke.go
		msgs := genai.Messages{
			genai.Message{
				Requests: []genai.Request{
					{
						Doc: genai.Doc{
							Src:      strings.NewReader("The capital of Quackiland is Quack. The Big Canard Statue is located in Quack."),
							Filename: "quackiland.txt",
						},
					},
					{Text: "What is the capital of Quackiland?"},
				},
			},
		}
		resp, err := newProvider(t).GenSync(t.Context(), msgs)
		if err != nil {
			t.Fatalf("GenSync with Doc input failed: %v", err)
		}
		if got := resp.String(); !regexp.MustCompile(`(?i)\bquack\b`).MatchString(got) {
			t.Errorf("expected response to contain 'Quack', got: %q", got)
		}
	})
	t.Run("Stdin", func(t *testing.T) {
		// Test piping from stdin with a file that has no extension and unseekable reader
		// (simulating os.Stdin's behavior)
		msgs := genai.Messages{
			genai.Message{
				Requests: []genai.Request{
					{
						Doc: genai.Doc{
							Src:      unseekableReader("The capital of Quackiland is Quack. The Big Canard Statue is located in Quack."),
							Filename: filepath.Base(os.Stdin.Name()),
						},
					},
					{Text: "What is the capital of Quackiland?"},
				},
			},
		}
		resp, err := newProvider(t).GenSync(t.Context(), msgs)
		if err != nil {
			t.Fatalf("GenSync with Doc input failed: %v", err)
		}
		if got := resp.String(); !regexp.MustCompile(`(?i)\bquack\b`).MatchString(got) {
			t.Errorf("expected response to contain 'Quack', got: %q", got)
		}
	})
}

// unseekableReaderType wraps a reader to prevent seeking operations, simulating os.Stdin behavior.
type unseekableReaderType struct {
	r io.Reader
}

func (u *unseekableReaderType) Read(p []byte) (int, error) {
	return u.r.Read(p)
}

func (u *unseekableReaderType) Seek(offset int64, whence int) (int64, error) {
	return 0, errors.New("seek not supported")
}

func unseekableReader(data string) io.ReadSeeker {
	return &unseekableReaderType{r: strings.NewReader(data)}
}
