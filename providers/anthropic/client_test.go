// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the Anthropic provider client.

package anthropic_test

import (
	"bytes"
	"context"
	_ "embed"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/maruel/roundtrippers"
	"gopkg.in/dnaeon/go-vcr.v4/pkg/recorder"

	"github.com/maruel/genai"
	"github.com/maruel/genai/internal/internaltest"
	"github.com/maruel/genai/internal/myrecorder"
	"github.com/maruel/genai/providers/anthropic"
	"github.com/maruel/genai/scoreboard"
	"github.com/maruel/genai/smoke"
	"github.com/maruel/genai/smoke/smoketest"
)

// modelsMeta is the same as in client.go.
type modelsData struct {
	Models map[string]modelData `json:"models"`
}

type modelData struct {
	MaxInputTokens  int64             `json:"max_input_tokens"`
	MaxOutputTokens int64             `json:"max_output_tokens"`
	Thinking        modelThinkingData `json:"thinking"`
	Effort          modelEffortData   `json:"effort,omitzero"`
}

type modelThinkingData struct {
	Enabled      bool `json:"enabled"`
	Adaptive     bool `json:"adaptive"`
	Disabled     bool `json:"disabled"`
	BetweenTools bool `json:"between_tools,omitzero"`
}

type modelEffortData struct {
	Low    bool `json:"low"`
	Medium bool `json:"medium"`
	High   bool `json:"high"`
	XHigh  bool `json:"xhigh"`
	Max    bool `json:"max"`
}

//nolint:paralleltest,tparallel // The parent owns a shared recording fixture and its cleanup.
func TestClient(t *testing.T) {
	testRecorder := internaltest.NewRecords()
	t.Cleanup(func() {
		if err := testRecorder.Close(); err != nil {
			t.Error(err)
		}
	})
	cl, err2 := getClientInner(t, func(h http.RoundTripper) http.RoundTripper {
		return testRecorder.RecordWithName(t, t.Name()+"/Warmup", h)
	})
	if err2 != nil {
		t.Fatal(err2)
	}
	cachedModels, err2 := cl.ListModels(t.Context())
	if err2 != nil {
		t.Fatal(err2)
	}

	// Verify that the embedded models.json is up to date with the live model list.
	t.Run("EmbeddedModels", func(t *testing.T) {
		t.Parallel()

		want := modelsData{Models: make(map[string]modelData)}
		for _, m := range cachedModels {
			am, ok := m.(*anthropic.Model)
			if !ok {
				t.Fatalf("unexpected model type %T", m)
			}
			if am.MaxTokens == 0 {
				t.Fatalf("model %s has no MaxTokens", am.ID)
			}
			want.Models[am.ID] = modelData{
				MaxInputTokens:  am.MaxInputTokens,
				MaxOutputTokens: am.MaxTokens,
				Thinking: modelThinkingData{
					Enabled:      am.Capabilities.Thinking.Types.Enabled.Supported,
					Adaptive:     am.Capabilities.Thinking.Types.Adaptive.Supported,
					Disabled:     am.Capabilities.Thinking.Types.Disabled.Supported,
					BetweenTools: am.Capabilities.Thinking.Types.BetweenTools.Supported,
				},
				Effort: modelEffortData{
					Low:    am.Capabilities.Effort.Low.Supported,
					Medium: am.Capabilities.Effort.Medium.Supported,
					High:   am.Capabilities.Effort.High.Supported,
					XHigh:  am.Capabilities.Effort.XHigh.Supported,
					Max:    am.Capabilities.Effort.Max.Supported,
				},
			}
		}
		b, err := json.Marshal(want, jsontext.Multiline(true), jsontext.WithIndent("  "), json.Deterministic(true))
		if err != nil {
			t.Fatal(err)
		}
		b = append(b, '\n')
		const path = "models.json"
		actual, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(b, actual) {
			if *updateModels {
				if err := os.WriteFile(path, b, 0o600); err != nil {
					t.Fatal(err)
				}
				t.Logf("Updated %s with %d models", path, len(want.Models))
			} else {
				got := modelsData{}
				if err := json.Unmarshal(actual, &got); err != nil {
					t.Fatal(err)
				}
				for id, m := range want.Models {
					if got.Models[id] != m {
						t.Fatalf("%s is out of date for %s, run with -update-models to regenerate it", path, id)
					}
				}
			}
		}
	})

	getClient := func(t *testing.T, m string, ropts ...recorder.Option) genai.Provider {
		opts := []genai.ProviderOption{genai.ProviderOptionPreloadedModels(cachedModels)}
		if m != "" {
			opts = append(opts, genai.ProviderOptionModel(m))
		}
		ci, err := getClientInner(t, func(h http.RoundTripper) http.RoundTripper {
			return testRecorder.Record(t, h, ropts...)
		}, opts...)
		if err != nil {
			t.Fatal(err)
		}
		return ci
	}

	t.Run("Capabilities", func(t *testing.T) {
		t.Parallel()

		internaltest.TestCapabilities(t, getClient(t, ""))
	})

	t.Run("GenAsync-Text", func(t *testing.T) {
		t.Parallel()

		internaltest.TestCapabilitiesGenAsync(t, getClient(t, string(genai.ModelCheap)))
	})

	t.Run("Scoreboard", func(t *testing.T) {
		t.Parallel()

		genaiModels, err := getClient(t, "").ListModels(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		var models []scoreboard.Model
		for _, m := range genaiModels {
			id := m.GetID()
			models = append(models, scoreboard.Model{Model: id})
			am := internaltest.AssertType[*anthropic.Model](t, m)
			if am.Capabilities.Thinking.Types.Enabled.Supported || am.Capabilities.Thinking.Types.Adaptive.Supported {
				models = append(models, scoreboard.Model{Model: id, Reason: true})
			}
		}

		getClientRT := func(t testing.TB, model scoreboard.Model, fn func(http.RoundTripper) http.RoundTripper) genai.Provider {
			popts := []genai.ProviderOption{
				genai.ProviderOptionPreloadedModels(cachedModels),
			}
			if model.Model != "" {
				popts = append(popts, genai.ProviderOptionModel(model.Model))
			}
			key := internaltest.GetEnv("ANTHROPIC_API_KEY")
			if key == "" {
				key = "<insert_api_key_here>"
			}
			popts = append(popts, genai.ProviderOptionAPIKey(key))
			if fn != nil {
				popts = append([]genai.ProviderOption{genai.ProviderOptionTransportWrapper(fn)}, popts...)
			}
			c, err := anthropic.New(t.Context(), popts...)
			if c != nil {
				internaltest.CleanupCloser(t, c)
			}
			if err != nil {
				t.Fatal(err)
			}
			if model.Reason {
				// Prefer ThinkingAdaptive with a system prompt to cue thinking for models that support it.
				// Without the system prompt, trivial smoke test prompts don't trigger adaptive thinking.
				supportsAdaptive := false
				for _, m := range cachedModels {
					if am, ok := m.(*anthropic.Model); ok && am.ID == model.Model && am.Capabilities.Thinking.Types.Adaptive.Supported {
						supportsAdaptive = true
						break
					}
				}
				if supportsAdaptive {
					return &internaltest.InjectOptions{
						Provider: c,
						Opts:     []genai.GenOption{&genai.GenOptionText{SystemPrompt: "Think step by step before answering."}},
					}
				}
				return &internaltest.InjectOptions{
					Provider: c,
					Opts:     []genai.GenOption{genai.EffortLow},
				}
			}
			return &internaltest.InjectOptions{
				Provider: c,
				Opts:     []genai.GenOption{genai.EffortOff},
			}
		}

		smoketest.Run(t, smoke.HTTP(testRecorder.Records, getClientRT), models, nil)
	})

	// This is a tricky test since batch operations can take up to 24h to complete.
	t.Run("Batch", func(t *testing.T) {
		t.Parallel()

		ctx := t.Context()
		// Using a cheap model.
		c := internaltest.AssertType[*anthropic.Client](t, getClient(t, "claude-haiku-4-5-20251001", myrecorder.TrimPolls()))
		msgs := genai.Messages{genai.NewTextMessage("Tell a joke in 10 words")}
		job, err := c.GenAsync(ctx, msgs)
		if err != nil {
			t.Fatal(err)
		}
		for {
			res, err := c.PokeResult(ctx, job)
			if err != nil {
				t.Fatal(err)
			}
			if res.Usage.FinishReason == genai.Pending {
				continue
			}
			if res.Usage.InputTokens == 0 || res.Usage.OutputTokens == 0 {
				t.Error("expected usage")
			}
			if res.Usage.FinishReason != genai.FinishedStop {
				t.Errorf("finish reason: %s", res.Usage.FinishReason)
			}
			if s := res.String(); len(s) < 15 {
				t.Errorf("not enough text: %q", s)
			}
			break
		}
	})

	t.Run("BatchCRUD", func(t *testing.T) {
		t.Parallel()

		ctx := t.Context()
		c := internaltest.AssertType[*anthropic.Client](t, getClient(t, "claude-haiku-4-5-20251001"))
		msgs := genai.Messages{genai.NewTextMessage("Say hello")}
		job, err := c.GenAsync(ctx, msgs)
		if err != nil {
			t.Fatal(err)
		}
		batchID := string(job)

		// GetBatch works on in-progress batches.
		t.Run("GetBatch", func(t *testing.T) {
			t.Parallel()

			b, err := c.GetBatch(ctx, batchID)
			if err != nil {
				t.Fatal(err)
			}
			if b.ID != batchID {
				t.Errorf("expected ID %q, got %q", batchID, b.ID)
			}
			if b.Type != "message_batch" {
				t.Errorf("expected type message_batch, got %q", b.Type)
			}
		})
		t.Run("ListBatches", func(t *testing.T) {
			t.Parallel()

			batches, err := c.ListBatches(ctx)
			if err != nil {
				t.Fatal(err)
			}
			found := false
			for _, b := range batches {
				if b.ID == batchID {
					found = true
					break
				}
			}
			if !found {
				t.Errorf("batch %s not found in list of %d batches", batchID, len(batches))
			}
		})

		// DeleteBatch requires the batch to have finished. Find an already-ended
		// batch from the list instead of waiting for the one we just created.
		t.Run("DeleteBatch", func(t *testing.T) {
			t.Parallel()

			batches, err := c.ListBatches(ctx)
			if err != nil {
				t.Fatal(err)
			}
			var ended string
			for _, b := range batches {
				if b.ProcessingStatus == "ended" {
					ended = b.ID
					break
				}
			}
			if ended == "" {
				t.Skip("no ended batch available to delete")
			}
			if err := c.DeleteBatch(ctx, ended); err != nil {
				t.Fatal(err)
			}
		})
	})

	t.Run("FileCRUD", func(t *testing.T) {
		t.Parallel()
		opts := []genai.ProviderOption{
			genai.ProviderOptionPreloadedModels(cachedModels),
		}
		ci, err := getClientInner(t, func(h http.RoundTripper) http.RoundTripper {
			return testRecorder.Record(t, h)
		}, opts...)
		if err != nil {
			t.Fatal(err)
		}
		c := internaltest.AssertType[*anthropic.Client](t, ci)
		ctx := t.Context()
		const content = "Hello from genai file upload test."

		// Upload.
		fm, err := c.FileUpload(ctx, "test.txt", strings.NewReader(content))
		if err != nil {
			t.Fatal(err)
		}
		if fm.ID == "" {
			t.Fatal("expected file ID")
		}
		if fm.Filename != "test.txt" {
			t.Errorf("Filename = %q, want %q", fm.Filename, "test.txt")
		}

		// GetMetadata.
		t.Run("GetMetadata", func(t *testing.T) {
			t.Parallel()

			m, err := c.FileGetMetadata(ctx, fm.ID)
			if err != nil {
				t.Fatal(err)
			}
			if m.ID != fm.ID {
				t.Errorf("ID = %q, want %q", m.ID, fm.ID)
			}
			if m.Filename != "test.txt" {
				t.Errorf("Filename = %q, want %q", m.Filename, "test.txt")
			}
		})

		// List.
		t.Run("List", func(t *testing.T) {
			t.Parallel()

			files, err := c.FileList(ctx)
			if err != nil {
				t.Fatal(err)
			}
			found := false
			for _, f := range files {
				if f.ID == fm.ID {
					found = true
					break
				}
			}
			if !found {
				t.Errorf("file %s not found in list of %d files", fm.ID, len(files))
			}
		})

		// Download. The file may not be downloadable immediately after upload;
		// poll until it is ready.
		t.Run("Download", func(t *testing.T) {
			t.Parallel()

			isRecording := internaltest.RecordMode(t) == myrecorder.ModeAll
			for {
				m, err := c.FileGetMetadata(ctx, fm.ID)
				if err != nil {
					t.Fatal(err)
				}
				if m.Downloadable {
					break
				}
				if !isRecording {
					t.Skip("file not yet downloadable and not recording")
				}
				t.Log("Waiting for file to become downloadable...")
				time.Sleep(time.Second) //nolint:idiomcheck // Poll live Anthropic API during recording.
			}
			rc, err := c.FileDownload(ctx, fm.ID)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = rc.Close() })
			got, err := io.ReadAll(rc)
			if err != nil {
				t.Fatal(err)
			}
			if string(got) != content {
				t.Errorf("content = %q, want %q", got, content)
			}
		})

		// Delete.
		t.Run("Delete", func(t *testing.T) {
			t.Parallel()

			if err := c.FileDelete(ctx, fm.ID); err != nil {
				t.Fatal(err)
			}
		})
	})

	t.Run("MCP", func(t *testing.T) {
		t.Parallel()

		// TODO: Re-record cassettes from a machine where Anthropic's MCP
		// connector can reach the Smithery server.
		t.Skip("MCP cassettes need re-recording with Smithery service token")
		// Anthropic MCP connector v2. See
		// https://docs.anthropic.com/en/docs/agents-and-tools/mcp-connector
		wrapper := func(h http.RoundTripper) http.RoundTripper {
			return &roundtrippers.Header{
				Transport: h,
				Header:    http.Header{"anthropic-beta": []string{"mcp-client-2025-11-20"}},
			}
		}
		// Get a Smithery service token from the API key.
		// See https://smithery.ai/docs/use/connect#service-tokens
		token, err := getSmitheryServiceToken(internaltest.GetEnv("SMITHERY_API_KEY"), "@simonfraserduncan/echo-mcp")
		if err != nil {
			t.Fatal(err)
		}
		prompt := "Use the echo tool to echo 'hello world'."
		msgs := genai.Messages{genai.NewTextMessage(prompt)}
		mcp := anthropic.MCPServer{
			Name:               "echo",
			Type:               "url",
			URL:                "https://server.smithery.ai/@simonfraserduncan/echo-mcp",
			AuthorizationToken: token,
		}
		toolset := anthropic.Tool{Type: anthropic.ToolMCPToolset, MCPServerName: "echo"}
		t.Run("GenSyncRaw", func(t *testing.T) {
			t.Parallel()

			cc, err := getClientInner(t, func(h http.RoundTripper) http.RoundTripper {
				return wrapper(testRecorder.Record(t, h))
			}, genai.ModelGood)
			if err != nil {
				log.Fatal(err)
			}
			c := internaltest.AssertType[*anthropic.Client](t, cc)
			// Use raw calls to use the MCP client. It is not yet generalized in genai.
			in := anthropic.ChatRequest{MCPServers: []anthropic.MCPServer{mcp}, Tools: []anthropic.Tool{toolset}}
			if err = in.Init(msgs, c.ModelID()); err != nil {
				t.Fatal(err)
			}
			out := anthropic.ChatResponse{}
			if err = c.GenSyncRaw(t.Context(), &in, &out); err != nil {
				t.Fatal(err)
			}
			res, err := out.ToResult()
			if err != nil {
				t.Fatal(err)
			}
			if got := res.String(); !strings.Contains(got, "echo") {
				t.Fatal(got)
			}
		})
		t.Run("GenStreamRaw", func(t *testing.T) {
			t.Parallel()

			cc, err := getClientInner(t, func(h http.RoundTripper) http.RoundTripper {
				return wrapper(testRecorder.Record(t, h))
			}, genai.ModelGood)
			if err != nil {
				log.Fatal(err)
			}
			c := internaltest.AssertType[*anthropic.Client](t, cc)
			// Use raw calls to use the MCP client. It is not yet generalized in genai.
			in := anthropic.ChatRequest{MCPServers: []anthropic.MCPServer{mcp}, Tools: []anthropic.Tool{toolset}}
			if err = in.Init(msgs, c.ModelID()); err != nil {
				t.Fatal(err)
			}
			chunks, finish := c.GenStreamRaw(t.Context(), &in)
			fragments, finish2 := anthropic.ProcessStream(chunks)
			res := genai.Result{}
			for f := range fragments {
				if f.IsZero() {
					continue
				}
				if err = f.Validate(); err != nil {
					t.Fatal(err)
				}
				if err = res.Accumulate(&f); err != nil {
					t.Fatal(err)
				}
			}
			if err = finish(); err != nil {
				t.Fatal(err)
			}
			if res.Usage, res.Logprobs, err = finish2(); err != nil {
				t.Fatal(err)
			}
			if got := res.String(); !strings.Contains(got, "echo") {
				t.Fatal(got)
			}
		})
	})

	t.Run("CountTokens", func(t *testing.T) {
		t.Parallel()

		c := internaltest.AssertType[*anthropic.Client](t, getClient(t, string(genai.ModelCheap)))
		msgs := genai.Messages{genai.NewTextMessage("Hello, world!")}
		resp, err := c.CountTokens(t.Context(), msgs)
		if err != nil {
			t.Fatal(err)
		}
		if resp.InputTokens <= 0 {
			t.Fatalf("expected positive input tokens, got %d", resp.InputTokens)
		}
	})

	t.Run("GetModel", func(t *testing.T) {
		t.Parallel()

		c := internaltest.AssertType[*anthropic.Client](t, getClient(t, ""))
		m, err := c.GetModel(t.Context(), "claude-sonnet-4-20250514")
		if err != nil {
			t.Fatal(err)
		}
		if m.ID != "claude-sonnet-4-20250514" {
			t.Errorf("ID = %q, want %q", m.ID, "claude-sonnet-4-20250514")
		}
		if m.DisplayName == "" {
			t.Error("expected DisplayName to be set")
		}
		if m.CreatedAt.IsZero() {
			t.Error("expected CreatedAt to be set")
		}
	})

	t.Run("ListModels", func(t *testing.T) {
		t.Parallel()

		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			c := paginationClient(t, "/v1/models", []internaltest.PageExchange{
				{Query: "limit=1000", Body: `{"data":[{"id":"model_1"}],"has_more":true,"last_id":"model/1+"}`},
				{Query: "after_id=model%2F1%2B&limit=1000", Body: `{"data":[{"id":"model_2"}],"has_more":false}`},
			})
			models, err := c.ListModels(t.Context())
			if err != nil {
				t.Fatal(err)
			}
			if len(models) != 2 || models[0].GetID() != "model_1" || models[1].GetID() != "model_2" {
				t.Fatalf("models = %v", models)
			}
		})
	})

	t.Run("ListBatches", func(t *testing.T) {
		t.Parallel()

		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			const first = `{"data":[{"id":"batch_1"}],"has_more":true,"last_id":"batch_1"}`
			c := paginationClient(t, "/v1/messages/batches", []internaltest.PageExchange{
				{Query: "limit=1000", Body: first},
				{Query: "limit=1000", Body: first},
				{Query: "after_id=batch_1&limit=1000", Body: `{"data":[{"id":"batch_2"}],"has_more":false}`},
			})
			p, err := c.ListBatchesRaw(t.Context())
			if err != nil {
				t.Fatal(err)
			}
			if !p.HasMore || p.LastID != "batch_1" {
				t.Fatalf("first page = %+v", p)
			}
			batches, err := c.ListBatches(t.Context())
			if err != nil {
				t.Fatal(err)
			}
			if len(batches) != 2 || batches[0].ID != "batch_1" || batches[1].ID != "batch_2" {
				t.Fatalf("batches = %v", batches)
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			t.Run("missing_cursor", func(t *testing.T) {
				t.Parallel()

				c := paginationClient(t, "/v1/messages/batches", []internaltest.PageExchange{
					{Query: "limit=1000", Body: `{"data":[{"id":"batch_1"}],"has_more":true}`},
				})
				out, err := c.ListBatches(t.Context())
				if err == nil || !strings.Contains(err.Error(), "missing after_id cursor") || out != nil {
					t.Fatalf("batches = %v, err = %v", out, err)
				}
			})
			t.Run("later_page_error", func(t *testing.T) {
				t.Parallel()

				c := paginationClient(t, "/v1/messages/batches", []internaltest.PageExchange{
					{Query: "limit=1000", Body: `{"data":[{"id":"batch_1"}],"has_more":true,"last_id":"batch_1"}`},
					{Query: "after_id=batch_1&limit=1000", Body: "invalid JSON"},
				})
				out, err := c.ListBatches(t.Context())
				if err == nil || out != nil {
					t.Fatalf("batches = %v, err = %v", out, err)
				}
			})
		})
	})

	t.Run("FileList", func(t *testing.T) {
		t.Parallel()

		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			c := paginationClient(t, "/v1/files", []internaltest.PageExchange{
				{Query: "beta=true&limit=1000", Body: `{"data":[{"id":"file_1"}],"has_more":true,"last_id":"file_1"}`},
				{Query: "after_id=file_1&beta=true&limit=1000", Body: `{"data":[{"id":"file_2"}],"next_page":"page/a+b"}`},
				{Query: "beta=true&limit=1000&page=page%2Fa%2Bb", Body: `{"data":[{"id":"file_3"}],"next_page":null}`},
			})
			files, err := c.FileList(t.Context())
			if err != nil {
				t.Fatal(err)
			}
			if len(files) != 3 || files[0].ID != "file_1" || files[1].ID != "file_2" || files[2].ID != "file_3" {
				t.Fatalf("files = %v", files)
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()

			t.Run("repeated_cursor", func(t *testing.T) {
				t.Parallel()

				c := paginationClient(t, "/v1/files", []internaltest.PageExchange{
					{Query: "beta=true&limit=1000", Body: `{"data":[],"next_page":"page_1"}`},
					{Query: "beta=true&limit=1000&page=page_1", Body: `{"data":[],"next_page":"page_2"}`},
					{Query: "beta=true&limit=1000&page=page_2", Body: `{"data":[],"next_page":"page_1"}`},
				})
				out, err := c.FileList(t.Context())
				if err == nil || !strings.Contains(err.Error(), "repeated page cursor") || out != nil {
					t.Fatalf("files = %v, err = %v", out, err)
				}
			})
		})
	})

	t.Run("Preferred", func(t *testing.T) {
		t.Parallel()

		internaltest.TestPreferredModels(t, func(st *testing.T, model string, modality genai.Modality) (genai.Provider, error) {
			opts := []genai.ProviderOption{
				genai.ProviderOptionModalities{modality},
				genai.ProviderOptionPreloadedModels(cachedModels),
			}
			if model != "" {
				opts = append(opts, genai.ProviderOptionModel(model))
			}
			return getClientInner(st, func(h http.RoundTripper) http.RoundTripper {
				return testRecorder.Record(st, h)
			}, opts...)
		})
	})

	t.Run("GenStream", func(t *testing.T) {
		t.Parallel()
		t.Run("error", func(t *testing.T) {
			t.Parallel()
			c := streamErrorClient(t)
			msgs := genai.Messages{genai.NewTextMessage("Hello")}
			fragments, finish := c.GenStream(t.Context(), msgs)
			var text strings.Builder
			for f := range fragments {
				text.WriteString(f.Text)
			}
			res, err := finish()
			if text.String() != "partial" || res.String() != "partial" {
				t.Fatalf("streamed text = %q, accumulated result = %q", text.String(), res.String())
			}
			er, ok := errors.AsType[*anthropic.ErrorResponse](err)
			if !ok || er.ErrorVal.Type != anthropic.ErrorOverloaded || er.ErrorVal.Message != "Overloaded" || er.RequestID != "req_stream" {
				t.Fatalf("stream error = %#v", err)
			}
		})
	})

	t.Run("GenStreamRaw", func(t *testing.T) {
		t.Parallel()
		t.Run("error", func(t *testing.T) {
			t.Parallel()
			c := streamErrorClient(t)
			msgs := genai.Messages{genai.NewTextMessage("Hello")}
			var req anthropic.ChatRequest
			if err := req.Init(msgs, c.ModelID()); err != nil {
				t.Fatal(err)
			}
			chunks, finish := c.GenStreamRaw(t.Context(), &req)
			var types []anthropic.ChunkType
			for pkt := range chunks {
				types = append(types, pkt.Type)
			}
			err := finish()
			if !slices.Equal(types, []anthropic.ChunkType{anthropic.ChunkMessageStart, anthropic.ChunkContentBlockStart}) {
				t.Fatalf("raw chunk types = %v", types)
			}
			er, ok := errors.AsType[*anthropic.ErrorResponse](err)
			if !ok || er.ErrorVal.Type != anthropic.ErrorOverloaded {
				t.Fatalf("stream error = %#v", err)
			}
		})
	})

	t.Run("ThinkingToolReplay", func(t *testing.T) {
		t.Parallel()

		// Anthropic requires the signed thinking block that precedes a tool_use
		// when the tool result is sent back.
		c := getClient(t, "claude-haiku-5-5")
		type prime struct {
			Number int `json:"number"`
		}
		tools := genai.GenOptionTools{Tools: []genai.ToolDef{{
			Name:        "report_prime",
			Description: "Report the prime number.",
			Callback: func(_ context.Context, p *prime) (string, error) {
				return fmt.Sprintf("%d recorded", p.Number), nil
			},
		}}}
		msgs := genai.Messages{genai.NewTextMessage("Reason carefully about which of 91, 111, 119 and 127 is prime, then call report_prime with it.")}
		var res genai.Result
		for range 2 {
			fragments, finish := c.GenStream(t.Context(), msgs, &tools, genai.EffortHigh)
			for range fragments {
			}
			var err error
			if res, err = finish(); err != nil {
				t.Fatal(err)
			}
			if len(msgs) == 3 {
				break
			}
			signed := slices.ContainsFunc(res.Replies, func(r genai.Reply) bool { return r.Reasoning != "" && r.Opaque["signature"] != nil })
			if !signed || !slices.ContainsFunc(res.Replies, func(r genai.Reply) bool { return !r.ToolCall.IsZero() }) {
				t.Fatalf("want signed thinking and a tool call: %+v", res.Replies)
			}
			results, err := res.DoToolCalls(t.Context(), tools.Tools)
			if err != nil {
				t.Fatal(err)
			}
			msgs = append(msgs, res.Message, results)
		}
		if !strings.Contains(res.String(), "127") {
			t.Fatalf("answer = %q", res.String())
		}
	})

	t.Run("TextOutputDocInput", func(t *testing.T) {
		t.Parallel()

		internaltest.TestTextOutputDocInput(t, func(t *testing.T) genai.Provider {
			return getClient(t, string(genai.ModelCheap))
		})
	})

	t.Run("errors", func(t *testing.T) {
		t.Parallel()

		data := []internaltest.ProviderError{
			{
				Name: "bad apiKey",
				Opts: []genai.ProviderOption{
					genai.ProviderOptionAPIKey("bad apiKey"),
					genai.ProviderOptionModel("claude-haiku-4-5-20251001"),
				},
				ErrGenSync:   "http 401\nauthentication_error: invalid x-api-key\nget a new API key at https://console.anthropic.com/settings/keys",
				ErrGenStream: "http 401\nauthentication_error: invalid x-api-key\nget a new API key at https://console.anthropic.com/settings/keys",
				ErrListModel: "http 401\nauthentication_error: invalid x-api-key\nget a new API key at https://console.anthropic.com/settings/keys",
			},
			{
				Name: "bad model",
				Opts: []genai.ProviderOption{
					genai.ProviderOptionModel("bad model"),
				},
				ErrGenSync:   "http 404\nnot_found_error: model: bad model",
				ErrGenStream: "http 404\nnot_found_error: model: bad model",
			},
		}
		f := func(t *testing.T, opts ...genai.ProviderOption) (genai.Provider, error) {
			opts = append(opts, genai.ProviderOptionModalities{genai.ModalityText})
			return getClientInner(t, func(h http.RoundTripper) http.RoundTripper {
				return testRecorder.Record(t, h)
			}, opts...)
		}
		internaltest.TestClientProviderErrors(t, f, data)
	})
}

func TestWithBeta(t *testing.T) {
	t.Parallel()

	const model = "claude-haiku-4-5-20251001"
	c, err := anthropic.New(t.Context(), genai.ProviderOptionAPIKey("test"), genai.ProviderOptionModel(model),
		genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper {
			return anthropicRoundTripFunc(func(r *http.Request) (*http.Response, error) {
				var body string
				switch r.URL.Path {
				case "/v1/messages":
					var p struct {
						Diagnostics struct {
							PreviousMessageID jsontext.Value `json:"previous_message_id"`
						} `json:"diagnostics"`
					}
					b, err := io.ReadAll(r.Body)
					if err != nil {
						return nil, err
					}
					if err := json.Unmarshal(b, &p); err != nil {
						return nil, err
					}
					if got := string(p.Diagnostics.PreviousMessageID); got != "null" {
						t.Errorf("first-turn previous_message_id = %q", got)
					}
					body = `{"id":"msg_test","type":"message","role":"assistant"}`
				case "/v1/messages/count_tokens":
					if got := r.Header.Get("Anthropic-Beta"); got != "example-beta,web-fetch-2025-09-10" {
						t.Errorf("count tokens beta header = %q", got)
					}
					var p struct {
						CacheControl struct {
							Type string `json:"type"`
							TTL  string `json:"ttl"`
						} `json:"cache_control"`
					}
					b, err := io.ReadAll(r.Body)
					if err != nil {
						return nil, err
					}
					if err := json.Unmarshal(b, &p); err != nil {
						return nil, err
					}
					if p.CacheControl.Type != "ephemeral" || p.CacheControl.TTL != "1h" {
						t.Errorf("cache control = %+v", p.CacheControl)
					}
					body = `{"input_tokens":10}`
				case "/v1/files":
					if got := r.Header.Get("Anthropic-Beta"); got != "files-api-2025-04-14,example-beta,web-fetch-2025-09-10" {
						t.Errorf("files beta header = %q", got)
					}
					body = `{"data":[{"id":"file_1","expires_at":"2026-12-08T00:00:00Z","scope":{"type":"session","id":"session_1"}}],"next_page":"page_2"}`
				default:
					return nil, fmt.Errorf("unexpected request path %q", r.URL.Path)
				}
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": {"application/json"}},
					Body:       io.NopCloser(strings.NewReader(body)),
				}, nil
			})
		}))
	if err != nil {
		t.Fatal(err)
	}
	internaltest.CleanupCloser(t, c)
	ctx := anthropic.WithBeta(t.Context(), "example-beta")
	ctx = anthropic.WithBeta(ctx, "web-fetch-2025-09-10")
	msgs := genai.Messages{genai.NewTextMessage("Hello")}
	in := anthropic.ChatRequest{Diagnostics: &anthropic.DiagnosticsRequest{}}
	if err := in.Init(msgs, model); err != nil {
		t.Fatal(err)
	}
	var out anthropic.ChatResponse
	if err := c.GenSyncRaw(ctx, &in, &out); err != nil {
		t.Fatal(err)
	}
	opts := &anthropic.GenOptionText{
		CacheControl: anthropic.CacheControl{Type: anthropic.CacheControlEphemeral, TTL: anthropic.CacheTTL1Hour},
	}
	n, err := c.CountTokens(ctx, msgs, opts, &genai.GenOptionWeb{Fetch: true})
	if err != nil {
		t.Fatal(err)
	}
	if n.InputTokens != 10 {
		t.Fatalf("input tokens = %d", n.InputTokens)
	}
	files, err := c.FileListRaw(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if files.NextPage != "page_2" || len(files.Data) != 1 {
		t.Fatalf("unexpected files page: %+v", files)
	}
	f := files.Data[0]
	if f.ExpiresAt.IsZero() || f.Scope.ID != "session_1" || f.Scope.Type != anthropic.FileScopeSession {
		t.Fatalf("unexpected file metadata: %+v", f)
	}
}

type anthropicRoundTripFunc func(*http.Request) (*http.Response, error)

func (f anthropicRoundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) {
	if r.Body != nil {
		defer func() { _ = r.Body.Close() }()
	}
	return f(r)
}

// TestModelIsolation verifies that a client's model list does not change the requests of another client.
func TestModelIsolation(t *testing.T) {
	t.Parallel()

	const model = "claude-haiku-4-5-20251001"
	count := func(t *testing.T, want string, preloaded []genai.Model) {
		opts := []genai.ProviderOption{
			genai.ProviderOptionAPIKey("test"), genai.ProviderOptionModel(model),
			genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper {
				return anthropicRoundTripFunc(func(r *http.Request) (*http.Response, error) {
					var got anthropic.CountTokensRequest
					if err := json.UnmarshalRead(r.Body, &got); err != nil {
						return nil, err
					}
					if string(got.Thinking.Type) != want {
						return nil, fmt.Errorf("thinking = %q, want %q", got.Thinking.Type, want)
					}
					return &http.Response{
						StatusCode: http.StatusOK,
						Header:     http.Header{"Content-Type": {"application/json"}},
						Body:       io.NopCloser(strings.NewReader(`{"input_tokens":1}`)),
					}, nil
				})
			}),
		}
		if preloaded != nil {
			opts = append(opts, genai.ProviderOptionPreloadedModels(preloaded))
		}
		c, err := anthropic.New(t.Context(), opts...)
		if err != nil {
			t.Fatal(err)
		}
		internaltest.CleanupCloser(t, c)
		if _, err := c.CountTokens(t.Context(), genai.Messages{genai.NewTextMessage("test")}); err != nil {
			t.Fatal(err)
		}
	}
	m := &anthropic.Model{ID: model, MaxTokens: 10}
	m.Capabilities.Thinking.Types.Adaptive.Supported = true
	count(t, "adaptive", []genai.Model{m})
	count(t, "disabled", nil)
}

func TestThinking(t *testing.T) {
	t.Parallel()

	msgs := genai.Messages{genai.NewTextMessage("test")}
	t.Run("valid", func(t *testing.T) {
		t.Parallel()

		t.Run("adaptive_max", func(t *testing.T) {
			t.Parallel()

			var r anthropic.ChatRequest
			if err := r.Init(msgs, "claude-opus-4-8", genai.EffortMax); err != nil {
				t.Fatal(err)
			}
			if r.Thinking.Type != anthropic.ThinkingAdaptive || r.Thinking.Display != anthropic.ThinkingDisplaySummarized || r.OutputConfig.Effort != anthropic.EffortMax {
				t.Fatalf("thinking: %+v effort: %s", r.Thinking, r.OutputConfig.Effort)
			}
		})
		t.Run("off_between_tools", func(t *testing.T) {
			t.Parallel()

			var r anthropic.ChatRequest
			if err := r.Init(msgs, "claude-sonnet-5-5", genai.EffortOff); err != nil {
				t.Fatal(err)
			}
			if r.Thinking != (anthropic.Thinking{Type: anthropic.ThinkingBetweenTools}) || r.OutputConfig.Effort != "" {
				t.Fatalf("thinking: %+v effort: %s", r.Thinking, r.OutputConfig.Effort)
			}
		})
		t.Run("budgeted", func(t *testing.T) {
			t.Parallel()

			var r anthropic.ChatRequest
			if err := r.Init(msgs, "claude-haiku-4-5-20251001", genai.EffortLow); err != nil {
				t.Fatal(err)
			}
			if r.Thinking.Type != anthropic.ThinkingEnabled || r.Thinking.BudgetTokens != 1024 {
				t.Fatalf("thinking: %+v", r.Thinking)
			}
		})
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()

		var r anthropic.ChatRequest
		if err := r.Init(msgs, "claude-haiku-4-5-20251001", genai.EffortLow, &genai.GenOptionText{MaxTokens: 1024}); err == nil {
			t.Fatal("accepted insufficient output budget")
		}
	})
}

func getClientInner(t *testing.T, fn func(http.RoundTripper) http.RoundTripper, opts ...genai.ProviderOption) (genai.Provider, error) {
	hasAPIKey := false
	for _, opt := range opts {
		if _, ok := opt.(genai.ProviderOptionAPIKey); ok {
			hasAPIKey = true
			break
		}
	}
	if !hasAPIKey {
		key := internaltest.GetEnv("ANTHROPIC_API_KEY")
		if key == "" {
			key = "<insert_api_key_here>"
		}
		opts = append(opts, genai.ProviderOptionAPIKey(key))
	}
	if fn != nil {
		opts = append([]genai.ProviderOption{genai.ProviderOptionTransportWrapper(fn)}, opts...)
	}
	c, err := anthropic.New(t.Context(), opts...)
	if c != nil {
		internaltest.CleanupCloser(t, c)
	}
	return c, err
}

func streamErrorClient(t *testing.T) *anthropic.Client {
	const body = "event: message_start\n" +
		"data: {\"type\":\"message_start\",\"message\":{\"role\":\"assistant\"}}\n\n" +
		"event: content_block_start\n" +
		"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"partial\"}}\n\n" +
		"data: {\"type\":\"error\",\n" +
		"data: \"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"},\"request_id\":\"req_stream\"}\n" +
		"event: error\n\n" +
		"event: content_block_delta\n" +
		"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"unexpected\"}}\n\n"
	c, err := anthropic.New(t.Context(), genai.ProviderOptionAPIKey("test"),
		genai.ProviderOptionModel("claude-haiku-4-5-20251001"),
		genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper {
			return anthropicRoundTripFunc(func(r *http.Request) (*http.Response, error) {
				if r.Method != http.MethodPost || r.URL.Path != "/v1/messages" {
					return nil, fmt.Errorf("unexpected request: %s %s", r.Method, r.URL)
				}
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": {"text/event-stream"}},
					Body:       io.NopCloser(strings.NewReader(body)),
				}, nil
			})
		}))
	if err != nil {
		t.Fatal(err)
	}
	internaltest.CleanupCloser(t, c)
	return c
}

func paginationClient(t *testing.T, path string, pages []internaltest.PageExchange) *anthropic.Client {
	c, err := anthropic.New(t.Context(), genai.ProviderOptionAPIKey("test"),
		genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper {
			return internaltest.NewPageTransport(t, path, pages)
		}))
	if err != nil {
		t.Fatal(err)
	}
	internaltest.CleanupCloser(t, c)
	return c
}

// getSmitheryServiceToken exchanges a Smithery API key for a scoped service
// token. See https://smithery.ai/docs/use/connect#service-tokens
func getSmitheryServiceToken(apiKey, namespace string) (string, error) {
	type tokenPolicy struct {
		Namespaces []string `json:"namespaces"`
		Resources  []string `json:"resources"`
		Operations []string `json:"operations"`
		TTL        string   `json:"ttl"`
	}
	body, err := json.Marshal(struct {
		Policy []tokenPolicy `json:"policy"`
	}{
		Policy: []tokenPolicy{{
			Namespaces: []string{namespace},
			Resources:  []string{"connections"},
			Operations: []string{"read", "execute"},
			TTL:        "1h",
		}},
	})
	if err != nil {
		return "", err
	}
	req, err := http.NewRequest(http.MethodPost, "https://registry.smithery.ai/tokens", bytes.NewReader(body)) //nolint:noctx // This live-test helper has no caller context.
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+apiKey)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return "", err
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK && resp.StatusCode != http.StatusCreated {
		b, _ := io.ReadAll(resp.Body)
		return "", fmt.Errorf("smithery token API error (status %d): %s", resp.StatusCode, b)
	}
	var result struct {
		Token string `json:"token"`
	}
	if err := json.UnmarshalRead(resp.Body, &result); err != nil {
		return "", err
	}
	return result.Token, nil
}

var updateModels = flag.Bool("update-models", false, "update models.json from ListModels data")
