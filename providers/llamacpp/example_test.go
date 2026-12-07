// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Example usage of the llama.cpp provider.

package llamacpp_test

import (
	"bytes"
	"context"
	"fmt"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"strings"

	"github.com/maruel/genai"
	"github.com/maruel/genai/providers/llamacpp"
	"github.com/maruel/genai/providers/llamacpp/llamacppsrv"
)

func ExampleClient_GenSync() {
	// Download and start the server.
	ctx := context.Background()
	// Start a server with a minimalist model: Qwen2 0.5B in Q2_K quantization.
	srv, err := startServer(ctx, "Qwen", "Qwen2-0.5B-Instruct-GGUF", "qwen2-0_5b-instruct-q2_k.gguf")
	if err != nil {
		log.Print(err)
		return
	}
	defer func() { _ = srv.Close() }()
	// Connect the provider.
	c, err := llamacpp.New(ctx, genai.ProviderOptionRemote(srv.URL()))
	if c != nil {
		defer func() {
			if err := c.Close(); err != nil {
				log.Printf("Close: %v", err)
			}
		}()
	}
	if err != nil {
		log.Print(err)
		return
	}
	msgs := genai.Messages{
		genai.NewTextMessage("Say hello. Reply with only one word."),
	}
	opts := genai.GenOptionText{
		Temperature: 0.01,
		MaxTokens:   50,
	}
	resp, err := c.GenSync(ctx, msgs, &opts, genai.GenOptionSeed(1))
	if err != nil {
		log.Print(err)
		return
	}
	log.Printf("Raw response: %#v", resp)
	// Normalize some of the variance. Obviously many models will still fail this test.
	fmt.Printf("Response: %s\n", strings.TrimRight(strings.TrimSpace(strings.ToLower(resp.String())), ".!"))
	// Disabled because it's slow in CI, especially on Windows.
	// // Output: Response: hello
}

// startServer starts a server using llama-server's built-in HuggingFace download.
// mmproj is auto-detected by llama-server when using -hf.
func startServer(ctx context.Context, author, repo, modelfile string) (*llamacppsrv.Server, error) {
	cache, err := filepath.Abs("testdata/tmp")
	if err != nil {
		return nil, err
	}
	if err := os.MkdirAll(cache, 0o750); err != nil {
		return nil, err
	}
	exe, err := llamacppsrv.DownloadVersion(ctx, http.DefaultClient, cache, llamacppsrv.Version)
	if err != nil {
		return nil, err
	}
	extraArgs := []string{"-hf", author + "/" + repo, "-hff", modelfile, "--no-warmup", "--jinja", "--flash-attn", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--cors-origins", "", "--no-cors-credentials", "--no-ui", "--no-slots", "--parallel", "4", "--kv-unified"}
	l, err := os.Create(filepath.Join(cache, "llama-server.log")) //nolint:gosec // Example-owned path.
	if err != nil {
		return nil, err
	}
	defer func() { _ = l.Close() }()
	return llamacppsrv.New(ctx, exe, &llamacppsrv.Config{Args: extraArgs, LogOutput: l})
}

// ExampleClient_SystemOne evaluates typed questions using a decision model.
// Start the server first: go run ./cmd/llama-serve -model ggml-org/Kev-4B-GGUF.
func ExampleClient_SystemOne() {
	ctx := context.Background()
	c, err := llamacpp.New(ctx)
	if err != nil {
		log.Print(err)
		return
	}
	q := genai.Questions{
		"billing": {Type: genai.QuestionNoul, Instructions: genai.Text("Is this request about billing?")},
	}
	res, err := c.SystemOne(ctx, &genai.SystemOneRequest{State: genai.Text("I was charged twice for my order."), Questions: q})
	if err != nil {
		log.Print(err)
		return
	}

	fmt.Println(res.Answers["billing"].Noul)
}

// ExampleClient_EmbedRaw obtains decoded pooled vectors and token usage.
func ExampleClient_EmbedRaw() {
	ctx := context.Background()
	c, err := llamacpp.New(ctx)
	if err != nil {
		log.Print(err)
		return
	}
	defer func() { _ = c.Close() }()
	var out llamacpp.EmbeddingResponse
	err = c.EmbedRaw(ctx, &llamacpp.EmbeddingRequest{Input: []llamacpp.EmbeddingInput{{Text: "task: search result | query: What causes the northern lights?"}}}, &out)
	if err != nil {
		log.Print(err)
		return
	}
	fmt.Printf("Returned %d dimensions using %d input tokens\n", len(out.Data[0].Embedding), out.Usage.PromptTokens)
}

// Generate WAV speech using an audio generation model loaded in llama-server.
func ExampleClient_SpeechRaw() {
	ctx := context.Background()
	c, err := llamacpp.New(ctx, genai.ProviderOptionRemote("http://localhost:8080"), genai.ProviderOptionModel("tts"))
	if err != nil {
		log.Print(err)
		return
	}
	defer func() {
		if err := c.Close(); err != nil {
			log.Print(err)
		}
	}()
	props, err := c.GetPropsRaw(ctx)
	if err != nil {
		log.Print(err)
		return
	}
	req := llamacpp.SpeechRequest{Input: "Hello.", Lang: "en", ResponseFormat: llamacpp.SpeechWAV}
	if len(props.Voices) != 0 {
		req.Voice = props.Voices[0]
	}
	var audio bytes.Buffer
	if _, err := c.SpeechRaw(ctx, &req, &audio); err != nil {
		log.Print(err)
		return
	}
	log.Printf("Generated %d WAV bytes", audio.Len())
}
