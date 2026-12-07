// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Example tests for the genai package.

package genai_test

import (
	"bytes"
	"context"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"fmt"
	"log"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/maruel/roundtrippers"

	"github.com/maruel/genai"
	"github.com/maruel/genai/adapters"
	"github.com/maruel/genai/providers/anthropic"
	"github.com/maruel/genai/providers/gemini"
	"github.com/maruel/genai/providers/llamacpp"
	"github.com/maruel/genai/providers/openaichat"
)

func ExampleProvider_genSync_vision() {
	// Supported by Anthropic, Gemini, Groq, Mistral, Ollama, OpenAI, TogetherAI.

	// Using a free small model for testing.
	// See https://ai.google.dev/gemini-api/docs/models/gemini?hl=en
	ctx := context.Background()
	c, err := gemini.New(ctx, genai.ProviderOptionModel("gemini-2.5-flash-lite"))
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
	bananaJpg, err := os.ReadFile("internal/internaltest/testdata/banana.jpg")
	if err != nil {
		log.Print(err)
		return
	}
	msgs := genai.Messages{
		{
			Requests: []genai.Request{
				{Text: "Is it a banana? Reply with only the word yes or no."},
				{Doc: genai.Doc{Filename: "banana.jpg", Src: bytes.NewReader(bananaJpg)}},
			},
		},
	}
	resp, err := c.GenSync(ctx, msgs)
	if err != nil {
		log.Print(err)
		return
	}
	fmt.Printf("Banana: %v\n", resp.String())
	// This would Output: Banana: yes
}

func ExampleClient_GenSync_jSON() {
	// Supported by Cerebras, Cloudflare, Cohere, DeepSeek, Gemini, Groq, HuggingFace, Mistral, Ollama, OpenAI, TogetherAI.

	// Using a free small model for testing.
	// See https://ai.google.dev/gemini-api/docs/models/gemini?hl=en
	ctx := context.Background()
	c, err := gemini.New(ctx, genai.ProviderOptionModel("gemini-2.5-flash-lite"))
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
		genai.NewTextMessage("Is a circle round? Reply as JSON with the form {\"round\": false} or {\"round\": true}."),
	}
	opts := genai.GenOptionText{ReplyAsJSON: true}
	resp, err := c.GenSync(ctx, msgs, &opts)
	if err != nil {
		log.Print(err)
		return
	}
	got := map[string]any{}
	if err := resp.Decode(&got); err != nil {
		log.Print(err)
		return
	}
	fmt.Printf("Round: %v\n", got["round"])
	// This would Output: Round: true
}

func ExampleClient_GenSync_jSON_schema() {
	// Generate the JSON schema for structured output using a Go struct.

	// Using a small model for testing.
	// See https://ai.google.dev/gemini-api/docs/models/gemini?hl=en
	ctx := context.Background()
	c, err := gemini.New(ctx, genai.ProviderOptionModel("gemini-2.5-flash-lite"))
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
		genai.NewTextMessage("Is a circle round? Reply as JSON."),
	}
	var got struct {
		Round bool `json:"round"`
	}
	opts := genai.GenOptionText{DecodeAs: got}
	resp, err := c.GenSync(ctx, msgs, &opts)
	if err != nil {
		log.Print(err)
		return
	}
	if err := resp.Decode(&got); err != nil {
		log.Print(err)
		return
	}
	fmt.Printf("Round: %v\n", got.Round)
	// This would Output: Round: true
}

func ExampleClient_GenSync_jSON_schema_raw() {
	// Use a raw JSONSchema when the schema is dynamic, loaded at runtime, or uses JSON Schema
	// features not expressible via Go struct tags.

	// Using a small model for testing.
	// See https://ai.google.dev/gemini-api/docs/models/gemini?hl=en
	ctx := context.Background()
	c, err := gemini.New(ctx, genai.ProviderOptionModel("gemini-2.5-flash-lite"))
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
		genai.NewTextMessage("Is a circle round? Reply as JSON."),
	}
	schema := genai.JSONSchema(`{
		"type": "object",
		"properties": {
			"round": {"type": "boolean", "description": "Whether the shape is round"}
		},
		"required": ["round"]
	}`)
	opts := genai.GenOptionText{DecodeAs: schema}
	resp, err := c.GenSync(ctx, msgs, &opts)
	if err != nil {
		log.Print(err)
		return
	}
	var got struct {
		Round bool `json:"round"`
	}
	if err := resp.Decode(&got); err != nil {
		log.Print(err)
		return
	}
	fmt.Printf("Round: %v\n", got.Round)
	// This would Output: Round: true
}

func ExampleProvider_genSync_pdf() {
	// Supported by Anthropic, Gemini, Mistral, OpenAI.

	// Using a free small model for testing.
	// See https://ai.google.dev/gemini-api/docs/models/gemini?hl=en
	ctx := context.Background()
	c, err := gemini.New(ctx, genai.ProviderOptionModel("gemini-2.5-flash-lite"))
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
	f, err := os.Open("internal/internaltest/testdata/hidden_word.pdf")
	if err != nil {
		log.Print(err)
		return
	}
	defer func() { _ = f.Close() }()
	msgs := genai.Messages{
		{
			Requests: []genai.Request{
				{Text: "What is the word? Reply with only the word."},
				{Doc: genai.Doc{Src: f}},
			},
		},
	}
	resp, err := c.GenSync(ctx, msgs)
	if err != nil {
		log.Print(err)
		return
	}
	fmt.Printf("Hidden word in PDF: %v\n", strings.ToLower(resp.String()))
	// This would Output: Hidden word in PDF: orange
}

func ExampleProvider_genSync_audio() {
	// Supported by Gemini, OpenAI.

	// Using a free small model for testing.
	// See https://ai.google.dev/gemini-api/docs/models/gemini?hl=en
	ctx := context.Background()
	c, err := gemini.New(ctx, genai.ProviderOptionModel("gemini-2.5-flash-lite"))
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
	f, err := os.Open("internal/internaltest/testdata/mystery_word.mp3")
	if err != nil {
		log.Print(err)
		return
	}
	defer func() { _ = f.Close() }()
	msgs := genai.Messages{
		{
			Requests: []genai.Request{
				{Text: "What is the word said? Reply with only the word."},
				{Doc: genai.Doc{Src: f}},
			},
		},
	}
	resp, err := c.GenSync(ctx, msgs)
	if err != nil {
		log.Print(err)
		return
	}
	fmt.Printf("Heard: %v\n", strings.TrimRight(strings.ToLower(resp.String()), "."))
	// This would Output: Heard: orange
}

func ExampleProvider_genSync_video() {
	// Supported by Gemini, TogetherAI.

	// Using a free small model for testing.
	// See https://ai.google.dev/gemini-api/docs/models/gemini?hl=en
	ctx := context.Background()
	c, err := gemini.New(ctx, genai.ProviderOptionModel("gemini-2.5-flash"))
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
	f, err := os.Open("internal/internaltest/testdata/animation.mp4")
	if err != nil {
		log.Print(err)
		return
	}
	defer func() { _ = f.Close() }()
	// TogetherAI seems to require separate messages for text and images.
	msgs := genai.Messages{
		genai.NewTextMessage("What is the word? Reply with exactly and only one word."),
		{Requests: []genai.Request{{Doc: genai.Doc{Src: f}}}},
	}
	resp, err := c.GenSync(ctx, msgs)
	if err != nil {
		log.Print(err)
		return
	}
	fmt.Printf("Saw: %v\n", strings.ToLower(resp.String()))
	// This would Output: Saw: banana
}

func ExampleProvider_GenStream() {
	// Supported by all providers.

	// Using a free small model for testing.
	// See https://ai.google.dev/gemini-api/docs/models/gemini?hl=en
	ctx := context.Background()
	c, err := gemini.New(ctx, genai.ProviderOptionModel("gemini-2.5-flash-lite"))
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
		genai.NewTextMessage("Say hello. Use only one word."),
	}
	opts := genai.GenOptionText{
		MaxTokens: 50,
	}
	fragments, finish := c.GenStream(ctx, msgs, &opts, genai.GenOptionSeed(1))
	for f := range fragments {
		_, _ = os.Stdout.WriteString(f.Text)
	}
	if _, err := finish(); err != nil {
		log.Print(err)
		return
	}
	// This would Output: Response: hello
}

func Example_genSyncWithToolCallLoop_with_custom_HTTP_Header() {
	// Modified version of the example in package adapters, with a custom header.
	//
	// As of June 2025, interleaved thinking can be enabled with a custom header.
	// https://docs.anthropic.com/en/docs/build-with-claude/extended-thinking#interleaved-thinking
	wrapper := func(h http.RoundTripper) http.RoundTripper {
		return &roundtrippers.Header{
			Transport: h,
			Header:    http.Header{"anthropic-beta": []string{"interleaved-thinking-2025-05-14"}},
		}
	}
	ctx := context.Background()
	c, err := anthropic.New(ctx, genai.ProviderOptionModel("claude-sonnet-4-20250514"), genai.ProviderOptionTransportWrapper(wrapper))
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
	msgs := genai.Messages{genai.NewTextMessage("What season is Montréal currently in?")}
	opts := genai.GenOptionTools{
		Tools: []genai.ToolDef{locationClockTime},
		// Force the LLM to do a tool call first.
		Force: genai.ToolCallRequired,
	}
	newMsgs, _, err := adapters.GenSyncWithToolCallLoop(ctx, c, msgs, &opts)
	if err != nil {
		log.Print(err)
		return
	}
	fmt.Printf("%s\n", newMsgs[len(newMsgs)-1].String())
}

var locationClockTime = genai.ToolDef{
	Name:        "get_today_date_current_clock_time",
	Description: "Get the current clock time and today's date.",
	Callback: func(ctx context.Context, e *location) (string, error) {
		if e.Location != "Montréal" {
			return "ask again with Montréal", nil
		}
		return time.Now().Format("Monday 2006-01-02 15:04:05"), nil
	},
}

type location struct {
	Location string `json:"location" json_description:"Location to ask the current time in"`
}

// ExampleQuestions declares typed questions under caller-selected names.
func ExampleQuestions() {
	questions := genai.Questions{
		"billing": {Type: genai.QuestionNoul, Instructions: genai.Text("Is this request about billing?")},
		"tone":    {Type: genai.QuestionChoice, Instructions: genai.Text("What is the tone of the customer?"), Choice: map[string]genai.DecisionContent{"calm": nil, "angry": nil}},
	}

	raw, err := json.Marshal(questions, jsontext.Multiline(true), jsontext.WithIndent("  "), json.Deterministic(true))
	if err != nil {
		log.Print(err)
		return
	}
	fmt.Printf("%s\n", raw)
	// Output:
	// {
	//   "billing": {
	//     "type": "noul",
	//     "instructions": "Is this request about billing?"
	//   },
	//   "tone": {
	//     "type": "choice",
	//     "instructions": "What is the tone of the customer?",
	//     "criteria": {
	//       "angry": null,
	//       "calm": null
	//     }
	//   }
	// }
}

func ExampleProvider_embed() {
	ctx := context.Background()
	c, err := gemini.New(ctx, genai.ProviderOptionModel("gemini-embedding-2"))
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
	if !c.Capabilities().Embed {
		log.Print("embedding endpoint is unavailable")
		return
	}
	sb := c.Scoreboard()
	if f := sb.Embedding(c.ModelID()); f != nil {
		fmt.Printf("Qualified default size: %d\n", f.Dimensions)
	} else {
		fmt.Println("Embedding model support is unmeasured")
	}
	out, err := c.Embed(ctx, &genai.EmbeddingRequest{
		Inputs:     []genai.Request{{Text: "A kitten plays with yarn."}, {Text: "A cat plays with string."}},
		Dimensions: 768,
	})
	if err != nil {
		log.Print(err)
		return
	}
	fmt.Printf("Returned %d vectors with %d dimensions\n", len(out.Embeddings), len(out.Embeddings[0]))
}

func ExampleRealtimeSession_manualTurns() {
	ctx := context.Background()
	// Run llama-server with a native audio model. The loaded model owns the
	// input and output sample rates. See the llamacppsrv package for a managed
	// runtime.
	c, err := llamacpp.New(ctx, genai.ProviderOptionRemote("http://127.0.0.1:8080"))
	if err != nil {
		log.Print(err)
		return
	}
	defer func() {
		if err := c.Close(); err != nil {
			log.Printf("Close: %v", err)
		}
	}()
	s, err := c.ConnectRealtime(ctx, &llamacpp.RealtimeOption{MaxOutputTokens: 256})
	if err != nil {
		log.Print(err)
		return
	}
	defer func() {
		if err := s.Close(); err != nil {
			log.Printf("Close: %v", err)
		}
	}()

	// A live application captures the microphone at s.Info().InputFormat.
	// This recorded turn is mono PCM16LE at the model's native input rate.
	pcm, err := os.ReadFile("question-16k.pcm")
	if err != nil {
		log.Print(err)
		return
	}
	if err := s.Send(ctx, genai.RealtimeInputContent{Audio: pcm, Commit: true, Generate: true}); err != nil {
		log.Print(err)
		return
	}

	// GenerationDone is not terminal: the provider may emit filler output or a
	// tool call before TurnDone. Keep receiving until TurnDone.
	for e, err := range s.Receive(ctx) {
		if err != nil {
			log.Print(err)
			return
		}
		switch e.Kind {
		case genai.RealtimeEventContentAudio:
			// Play e.Content.Audio at s.Info().OutputFormat.
		case genai.RealtimeEventContentText:
			fmt.Print(e.Content.Text)
		case genai.RealtimeEventContentToolCalls:
			results := make([]genai.ToolCallResult, len(e.Content.ToolCalls))
			for i := range e.Content.ToolCalls {
				results[i] = genai.ToolCallResult{ID: e.Content.ToolCalls[i].ID, Name: e.Content.ToolCalls[i].Name, Result: `{"ok":true}`}
			}
			if err := s.Send(ctx, genai.RealtimeInputContent{ToolResults: results, Generate: true}); err != nil {
				log.Print(err)
				return
			}
		case genai.RealtimeEventTurnDone:
			// TurnDone is terminal: no content or tool call follows it.
			return
		default:
		}
	}
}

func ExampleRealtimeSession_serverTurns() {
	ctx := context.Background()
	// llama.cpp supports manual turns only. Use a provider with server turn
	// detection, such as OpenAI Realtime, for this mode.
	c, err := openaichat.New(ctx, genai.ProviderOptionModel("gpt-realtime-2.1"))
	if err != nil {
		log.Print(err)
		return
	}
	defer func() {
		if err := c.Close(); err != nil {
			log.Printf("Close: %v", err)
		}
	}()
	s, err := c.ConnectRealtime(ctx, &genai.RealtimeOptionAudio{OutputTranscription: true})
	if err != nil {
		log.Print(err)
		return
	}
	defer func() {
		if err := s.Close(); err != nil {
			log.Printf("Close: %v", err)
		}
	}()

	// Send a text turn. A microphone loop would send Audio at
	// s.Info().InputFormat instead and let the provider detect the turn end.
	if err := s.Send(ctx, genai.RealtimeInputContent{Text: "Say hello in one word.", Generate: true}); err != nil {
		log.Print(err)
		return
	}
	// GenerationDone is not terminal. Continue until TurnDone, which marks the
	// end of the turn and is never followed by content or tool calls.
	for e, err := range s.Receive(ctx) {
		if err != nil {
			log.Print(err)
			return
		}
		switch e.Kind {
		case genai.RealtimeEventContentAudio:
			// Play e.Content.Audio at s.Info().OutputFormat.
		case genai.RealtimeEventTranscriptOutput:
			fmt.Print(e.Content.Text)
		case genai.RealtimeEventError:
			log.Printf("Provider rejected a command: %v", e.Error)
		case genai.RealtimeEventInterrupted:
			// Stop playback and discard queued audio.
		case genai.RealtimeEventTurnDone:
			// TurnDone is terminal: no content or tool call follows it.
			return
		default:
		}
	}
}
