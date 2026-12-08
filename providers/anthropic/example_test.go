// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Example usage of the Anthropic provider.

package anthropic_test

import (
	"context"
	"fmt"
	"log"
	"net/http"
	"os"

	"github.com/maruel/roundtrippers"
	"gopkg.in/dnaeon/go-vcr.v4/pkg/recorder"

	"github.com/maruel/genai"
	"github.com/maruel/genai/httprecord"
	"github.com/maruel/genai/providers/anthropic"
)

func ExampleNew_mCP_client() {
	// Anthropic requires an HTTP header to enable MCP use. See
	// https://docs.anthropic.com/en/docs/agents-and-tools/mcp-connector
	wrapper := func(h http.RoundTripper) http.RoundTripper {
		return &roundtrippers.Header{
			Transport: h,
			Header:    http.Header{"anthropic-beta": []string{"mcp-client-2025-11-20"}},
		}
	}
	ctx := context.Background()
	c, err := anthropic.New(ctx, genai.ProviderOptionTransportWrapper(wrapper))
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
		genai.NewTextMessage("Use the echo tool to echo 'hello world'."),
	}
	// Use raw calls to use the MCP client. It is not yet generalized in genai.
	in := anthropic.ChatRequest{}
	if err = in.Init(msgs, c.ModelID()); err != nil {
		log.Print(err)
		return
	}
	// Use an echo MCP server for testing purposes.
	in.MCPServers = []anthropic.MCPServer{
		{
			Name:               "echo",
			Type:               "url",
			URL:                "https://server.smithery.ai/@simonfraserduncan/echo-mcp",
			AuthorizationToken: os.Getenv("SMITHERY_API_KEY"),
		},
	}
	in.Tools = append(in.Tools, anthropic.Tool{
		Type:          anthropic.ToolMCPToolset,
		MCPServerName: "echo",
	})
	out := anthropic.ChatResponse{}
	if err = c.GenSyncRaw(ctx, &in, &out); err != nil {
		log.Print(err)
		return
	}
	res, err := out.ToResult()
	if err != nil {
		log.Print(err)
		return
	}
	fmt.Printf("Reply: %s\n", res.String())
}

func ExampleNew_hTTP_record() {
	// Example to do HTTP recording and playback for smoke testing.
	// The example recording is in testdata/example.yaml.
	var rr *recorder.Recorder
	defer func() {
		// In a smoke test, use t.Cleanup().
		if rr != nil {
			if err := rr.Stop(); err != nil {
				log.Printf("Failed saving recordings: %v", err)
			}
		}
	}()

	// Simple trick to force recording via an environment variable.
	mode := recorder.ModeRecordOnce
	if os.Getenv("RECORD") == "all" {
		mode = recorder.ModeRecordOnly
	}
	wrapper := func(h http.RoundTripper) http.RoundTripper {
		var err error
		rr, err = httprecord.New("testdata/example", h, recorder.WithMode(mode))
		if err != nil {
			log.Fatal(err)
		}
		return rr
	}
	// When playing back the smoke test, no API key is needed. Insert a fake API key.
	var opts []genai.ProviderOption
	if os.Getenv("ANTHROPIC_API_KEY") == "" {
		opts = append(opts, genai.ProviderOptionAPIKey("<insert_api_key_here>"))
	}
	ctx := context.Background()
	c, err := anthropic.New(ctx, append([]genai.ProviderOption{genai.ProviderOptionTransportWrapper(wrapper)}, opts...)...)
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
	models, err := c.ListModels(ctx)
	if err != nil {
		log.Print(err)
		return
	}
	if len(models) > 1 {
		fmt.Println("Found multiple models")
	}
	// Output:
	// Found multiple models
}
