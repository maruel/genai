// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Package providers is the root of all standard providers.
//
// It contains a registry of all known providers.
package providers

import (
	"context"
	"sync"

	"github.com/maruel/genai"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/providers/alibaba"
	"github.com/maruel/genai/providers/anthropic"
	"github.com/maruel/genai/providers/antigravity"
	"github.com/maruel/genai/providers/baseten"
	"github.com/maruel/genai/providers/bfl"
	"github.com/maruel/genai/providers/cerebras"
	"github.com/maruel/genai/providers/claudecode"
	"github.com/maruel/genai/providers/cloudflare"
	"github.com/maruel/genai/providers/codex"
	"github.com/maruel/genai/providers/cohere"
	"github.com/maruel/genai/providers/deepseek"
	"github.com/maruel/genai/providers/dsh"
	"github.com/maruel/genai/providers/gemini"
	"github.com/maruel/genai/providers/groq"
	"github.com/maruel/genai/providers/huggingface"
	"github.com/maruel/genai/providers/llamacpp"
	"github.com/maruel/genai/providers/mistral"
	"github.com/maruel/genai/providers/ollama"
	"github.com/maruel/genai/providers/openaichat"
	"github.com/maruel/genai/providers/openaicompatible"
	"github.com/maruel/genai/providers/openairesponses"
	"github.com/maruel/genai/providers/opencode"
	"github.com/maruel/genai/providers/openrouter"
	"github.com/maruel/genai/providers/pi"
	"github.com/maruel/genai/providers/pollinations"
	"github.com/maruel/genai/providers/togetherai"
	"github.com/maruel/genai/providers/typesafe"
	"github.com/maruel/genai/providers/xiaomi"
	"github.com/maruel/genai/scoreboard"
)

// Config is a registry entry.
type Config struct {
	// APIKeyEnvVar is the environment variable Factory reads when
	// [genai.ProviderOptionAPIKey] is absent. Empty means the provider takes no key.
	APIKeyEnvVar string
	// APIKeyOptional is true when Factory succeeds without a key, as for a
	// local server that only some deployments protect.
	APIKeyOptional bool
	Alias          string
	// IsCLI is true for providers that launch a subprocess instead of making
	// HTTP requests. CLI providers accept [genai.ProviderOptionStarterWrapper] but not
	// [genai.ProviderOptionTransportWrapper].
	IsCLI   bool
	Factory func(ctx context.Context, opts ...genai.ProviderOption) (genai.Provider, error)
	// Scoreboard returns the provider's scoreboard without constructing a
	// client, as [genai.Provider.Scoreboard] would. It is nil when provider
	// options select the scoreboard, as alibaba's backend does.
	Scoreboard func() scoreboard.Score
}

// All is a easy way to propose the user to load any of the supported provider.
//
// The keys are aliases and there can be duplicate aliases. "openai" links to "openairesponses". Use
// [genai.Provider.Name] to get the real provider name.
var All = map[string]Config{
	"alibaba": { //nolint:gosec // The API key field holds an environment variable name, not a credential.
		APIKeyEnvVar: "DASHSCOPE_API_KEY",
		Factory: func(ctx context.Context, opts ...genai.ProviderOption) (genai.Provider, error) {
			p, err := alibaba.New(ctx, opts...)
			if p == nil {
				return nil, err
			}
			return p, err
		},
	},
	"anthropic": { //nolint:gosec // The API key field holds an environment variable name, not a credential.
		APIKeyEnvVar: "ANTHROPIC_API_KEY",
		Scoreboard:   anthropic.Scoreboard,
		Factory: func(ctx context.Context, opts ...genai.ProviderOption) (genai.Provider, error) {
			p, err := anthropic.New(ctx, opts...)
			if p == nil {
				return nil, err
			}
			return p, err
		},
	},
	"antigravity": {
		IsCLI:      true,
		Scoreboard: antigravity.Scoreboard,
		Factory: func(ctx context.Context, opts ...genai.ProviderOption) (genai.Provider, error) {
			p, err := antigravity.New(ctx, opts...)
			if p == nil {
				return nil, err
			}
			return p, err
		},
	},
	"baseten": { //nolint:gosec // The API key field holds an environment variable name, not a credential.
		APIKeyEnvVar: "BASETEN_API_KEY",
		Scoreboard:   baseten.Scoreboard,
		Factory: func(ctx context.Context, opts ...genai.ProviderOption) (genai.Provider, error) {
			p, err := baseten.New(ctx, opts...)
			if p == nil {
				return nil, err
			}
			return p, err
		},
	},
	"bfl": { //nolint:gosec // The API key field holds an environment variable name, not a credential.
		APIKeyEnvVar: "BFL_API_KEY",
		Scoreboard:   bfl.Scoreboard,
		Factory: func(ctx context.Context, opts ...genai.ProviderOption) (genai.Provider, error) {
			p, err := bfl.New(ctx, opts...)
			if p == nil {
				return nil, err
			}
			return p, err
		},
	},
	"cerebras": { //nolint:gosec // The API key field holds an environment variable name, not a credential.
		APIKeyEnvVar: "CEREBRAS_API_KEY",
		Scoreboard:   cerebras.Scoreboard,
		Factory: func(ctx context.Context, opts ...genai.ProviderOption) (genai.Provider, error) {
			p, err := cerebras.New(ctx, opts...)
			if p == nil {
				return nil, err
			}
			return p, err
		},
	},
	"claudecode": {
		IsCLI:      true,
		Scoreboard: claudecode.Scoreboard,
		Factory: func(ctx context.Context, opts ...genai.ProviderOption) (genai.Provider, error) {
			p, err := claudecode.New(ctx, opts...)
			if p == nil {
				return nil, err
			}
			return p, err
		},
	},
	"codex": {
		IsCLI:      true,
		Scoreboard: codex.Scoreboard,
		Factory: func(ctx context.Context, opts ...genai.ProviderOption) (genai.Provider, error) {
			p, err := codex.New(ctx, opts...)
			if p == nil {
				return nil, err
			}
			return p, err
		},
	},
	"cloudflare": { //nolint:gosec // The API key field holds an environment variable name, not a credential.
		APIKeyEnvVar: "CLOUDFLARE_API_KEY",
		Scoreboard:   cloudflare.Scoreboard,
		Factory: func(ctx context.Context, opts ...genai.ProviderOption) (genai.Provider, error) {
			p, err := cloudflare.New(ctx, opts...)
			if p == nil {
				return nil, err
			}
			return p, err
		},
	},
	"cohere": { //nolint:gosec // The API key field holds an environment variable name, not a credential.
		APIKeyEnvVar: "COHERE_API_KEY",
		Scoreboard:   cohere.Scoreboard,
		Factory: func(ctx context.Context, opts ...genai.ProviderOption) (genai.Provider, error) {
			p, err := cohere.New(ctx, opts...)
			if p == nil {
				return nil, err
			}
			return p, err
		},
	},
	"deepseek": { //nolint:gosec // The API key field holds an environment variable name, not a credential.
		APIKeyEnvVar: "DEEPSEEK_API_KEY",
		Scoreboard:   deepseek.Scoreboard,
		Factory: func(ctx context.Context, opts ...genai.ProviderOption) (genai.Provider, error) {
			p, err := deepseek.New(ctx, opts...)
			if p == nil {
				return nil, err
			}
			return p, err
		},
	},
	"dsh": {
		IsCLI:      true,
		Scoreboard: dsh.Scoreboard,
		Factory: func(ctx context.Context, opts ...genai.ProviderOption) (genai.Provider, error) {
			p, err := dsh.New(ctx, opts...)
			if p == nil {
				return nil, err
			}
			return p, err
		},
	},
	"gemini": { //nolint:gosec // The API key field holds an environment variable name, not a credential.
		APIKeyEnvVar: "GEMINI_API_KEY",
		Scoreboard:   gemini.Scoreboard,
		Factory: func(ctx context.Context, opts ...genai.ProviderOption) (genai.Provider, error) {
			p, err := gemini.New(ctx, opts...)
			if p == nil {
				return nil, err
			}
			return p, err
		},
	},
	"groq": { //nolint:gosec // The API key field holds an environment variable name, not a credential.
		APIKeyEnvVar: "GROQ_API_KEY",
		Scoreboard:   groq.Scoreboard,
		Factory: func(ctx context.Context, opts ...genai.ProviderOption) (genai.Provider, error) {
			p, err := groq.New(ctx, opts...)
			if p == nil {
				return nil, err
			}
			return p, err
		},
	},
	"huggingface": {
		APIKeyEnvVar: "HUGGINGFACE_API_KEY",
		Scoreboard:   huggingface.Scoreboard,
		Factory: func(ctx context.Context, opts ...genai.ProviderOption) (genai.Provider, error) {
			p, err := huggingface.New(ctx, opts...)
			if p == nil {
				return nil, err
			}
			return p, err
		},
	},
	"llamacpp": { //nolint:gosec // The API key field holds an environment variable name, not a credential.
		APIKeyEnvVar:   "LLAMA_API_KEY",
		APIKeyOptional: true,
		Scoreboard:     llamacpp.Scoreboard,
		Factory: func(ctx context.Context, opts ...genai.ProviderOption) (genai.Provider, error) {
			p, err := llamacpp.New(ctx, opts...)
			if p == nil {
				return nil, err
			}
			return p, err
		},
	},
	"mistral": { //nolint:gosec // The API key field holds an environment variable name, not a credential.
		APIKeyEnvVar: "MISTRAL_API_KEY",
		Scoreboard:   mistral.Scoreboard,
		Factory: func(ctx context.Context, opts ...genai.ProviderOption) (genai.Provider, error) {
			p, err := mistral.New(ctx, opts...)
			if p == nil {
				return nil, err
			}
			return p, err
		},
	},
	"ollama": { //nolint:gosec // The API key field holds an environment variable name, not a credential.
		APIKeyEnvVar:   "OLLAMA_API_KEY",
		APIKeyOptional: true,
		Scoreboard:     ollama.Scoreboard,
		Factory: func(ctx context.Context, opts ...genai.ProviderOption) (genai.Provider, error) {
			p, err := ollama.New(ctx, opts...)
			if p == nil {
				return nil, err
			}
			return p, err
		},
	},
	"openai": { //nolint:gosec // The API key field holds an environment variable name, not a credential.
		APIKeyEnvVar: "OPENAI_API_KEY",
		Alias:        "openairesponses",
		Scoreboard:   openairesponses.Scoreboard,
		Factory: func(ctx context.Context, opts ...genai.ProviderOption) (genai.Provider, error) {
			p, err := openairesponses.New(ctx, opts...)
			if p == nil {
				return nil, err
			}
			return p, err
		},
	},
	"openaichat": { //nolint:gosec // The API key field holds an environment variable name, not a credential.
		APIKeyEnvVar: "OPENAI_API_KEY",
		Scoreboard:   openaichat.Scoreboard,
		Factory: func(ctx context.Context, opts ...genai.ProviderOption) (genai.Provider, error) {
			p, err := openaichat.New(ctx, opts...)
			if p == nil {
				return nil, err
			}
			return p, err
		},
	},
	"openairesponses": { //nolint:gosec // The API key field holds an environment variable name, not a credential.
		APIKeyEnvVar: "OPENAI_API_KEY",
		Scoreboard:   openairesponses.Scoreboard,
		Factory: func(ctx context.Context, opts ...genai.ProviderOption) (genai.Provider, error) {
			p, err := openairesponses.New(ctx, opts...)
			if p == nil {
				return nil, err
			}
			return p, err
		},
	},
	"openaicompatible": {
		Scoreboard: openaicompatible.Scoreboard,
		Factory: func(ctx context.Context, opts ...genai.ProviderOption) (genai.Provider, error) {
			p, err := openaicompatible.New(ctx, opts...)
			if p == nil {
				return nil, err
			}
			return p, err
		},
	},
	"opencode": {
		IsCLI:      true,
		Scoreboard: opencode.Scoreboard,
		Factory: func(ctx context.Context, opts ...genai.ProviderOption) (genai.Provider, error) {
			p, err := opencode.New(ctx, opts...)
			if p == nil {
				return nil, err
			}
			return p, err
		},
	},
	"pi": {
		IsCLI:      true,
		Scoreboard: pi.Scoreboard,
		Factory: func(ctx context.Context, opts ...genai.ProviderOption) (genai.Provider, error) {
			p, err := pi.New(ctx, opts...)
			if p == nil {
				return nil, err
			}
			return p, err
		},
	},
	"openrouter": { //nolint:gosec // The API key field holds an environment variable name, not a credential.
		APIKeyEnvVar: "OPENROUTER_API_KEY",
		Scoreboard:   openrouter.Scoreboard,
		Factory: func(ctx context.Context, opts ...genai.ProviderOption) (genai.Provider, error) {
			p, err := openrouter.New(ctx, opts...)
			if p == nil {
				return nil, err
			}
			return p, err
		},
	},
	"pollinations": {
		APIKeyEnvVar:   "POLLINATIONS_API_KEY",
		APIKeyOptional: true,
		Scoreboard:     pollinations.Scoreboard,
		Factory: func(ctx context.Context, opts ...genai.ProviderOption) (genai.Provider, error) {
			p, err := pollinations.New(ctx, opts...)
			if p == nil {
				return nil, err
			}
			return p, err
		},
	},
	"togetherai": {
		APIKeyEnvVar: "TOGETHER_API_KEY",
		Scoreboard:   togetherai.Scoreboard,
		Factory: func(ctx context.Context, opts ...genai.ProviderOption) (genai.Provider, error) {
			p, err := togetherai.New(ctx, opts...)
			if p == nil {
				return nil, err
			}
			return p, err
		},
	},
	"typesafe": { //nolint:gosec // The API key field holds an environment variable name, not a credential.
		APIKeyEnvVar: "TYPESAFE_API_KEY",
		Scoreboard:   typesafe.Scoreboard,
		Factory: func(ctx context.Context, opts ...genai.ProviderOption) (genai.Provider, error) {
			p, err := typesafe.New(ctx, opts...)
			if p == nil {
				return nil, err
			}
			return p, err
		},
	},
	"xiaomi": { //nolint:gosec // The API key field holds an environment variable name, not a credential.
		APIKeyEnvVar: "MIMO_API_KEY",
		Scoreboard:   xiaomi.Scoreboard,
		Factory: func(ctx context.Context, opts ...genai.ProviderOption) (genai.Provider, error) {
			p, err := xiaomi.New(ctx, opts...)
			if p == nil {
				return nil, err
			}
			return p, err
		},
	},
}

// Available returns the factories that are valid.
//
// It probes all factories concurrently and closes each probe client before
// returning. Close errors are logged and do not affect availability.
func Available(ctx context.Context) map[string]Config {
	var mu sync.Mutex
	avail := map[string]Config{}
	var wg sync.WaitGroup
	for name, cfg := range All {
		wg.Go(func() {
			c, err := cfg.Factory(ctx)
			if err == nil {
				if p, ok := c.(genai.ProviderPing); ok {
					err = p.Ping(ctx)
				}
				if err == nil {
					mu.Lock()
					avail[name] = cfg
					mu.Unlock()
				}
			}
			if c != nil {
				if err := c.Close(); err != nil {
					internal.Logger(ctx).WarnContext(ctx, "Failed to close availability probe", "provider", name, "err", err)
				}
			}
		})
	}
	wg.Wait()
	return avail
}
