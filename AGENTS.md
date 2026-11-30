# Agent Development Guide

## Commands

- **Test:** `make test` (Go tests, coverage, and benchmark smoke checks)
- **Test with filter**: `go test ./<directory>`
- **Retrieve documentation**: `godoc -all ./<directory>`
- **Weekly model regeneration**: `./scripts/regen_weekly.sh`
  - Requires live provider credentials. The script fails before changing files if any required env var is missing.
  - Required env vars: `ANTHROPIC_API_KEY`, `BASETEN_API_KEY`, `CEREBRAS_API_KEY`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_KEY`, `COHERE_API_KEY`, `DEEPSEEK_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY`, `HUGGINGFACE_API_KEY`, `MISTRAL_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `TOGETHER_API_KEY`, `TYPESAFE_API_KEY`, `MIMO_API_KEY`, and one of `DASHSCOPE_API_KEY_INTL`, `DASHSCOPE_API_KEY_US`, `DASHSCOPE_API_KEY_CN`, or `DASHSCOPE_API_KEY`.
  - It installs `cmd/list-models` and `cmd/scoreboard`, writes `docs/MODELS.md`, then runs `go generate ./...`.
  - If a provider fails after the env check, inspect the `list-models -strict -provider <provider>` error. The script deletes that provider's `Warmup.yaml` and runs `go test ./providers/<provider>/...` to expose stale recording issues. Never use `RECORD=all`.
- **Manual recording refresh**: `./scripts/refresh_warmups.sh [--from PROVIDER]`
  - Re-records every provider `Warmup.yaml` and `.ndjson` fixture, updates scoreboards for model-list changes, and regenerates generated documentation.
  - Uses a 60-minute per-provider test timeout because live reasoning and subprocess recordings can exceed Go's 10-minute default.
  - Use `--from PROVIDER` to resume after a failed provider without deleting or requiring credentials for earlier providers.
  - Requires credentials and authenticated CLIs for each provider it runs. It is intentionally separate from the weekly model-list job because new models can require scoreboard updates.

## Release notes

The README, package documentation, examples, and generated provider docs live in this repo.
When a change affects users or API consumers, update [RELEASE_NOTES.md](RELEASE_NOTES.md)
in the same change. Describe the outcome and any upgrade action. Keep in-repo docs current.

At the release cut, run `go tool release preview vX.Y.Z` from a genai checkout and review the public body.
Run `go tool release start vX.Y.Z --commit <sha>` with the previewed SHA to dispatch the release workflow.
The workflow requires a successful `test.yml` push run for the reviewed commit. It tags a child
commit that resets the pending notes and publishes the public notes from the reviewed commit.
Keep the default branch at the reviewed commit until the workflow pushes the release commit.
If the branch advances before that push, preview the new tip and start a new run. If publication
fails after the push, rerun the failed job in the same Actions run.
[Module release workflow](https://github.com/maruel/release/blob/v0.1.3/README.md#adopt-the-module-workflow)

## Gating Checks

Before submitting changes, run `make fix`, `make verify`, `go generate ./...`, and `make test`.
`.editorconfig` is the source of truth for indentation and width.

## Git Hooks

Run `scripts/install-git-hooks.sh` after cloning or whenever Git hooks need to be restored. The hooks reject
dirty worktrees, unexpected binary files, stale `AGENTS.md` indexes, unformatted staged Go files, incomplete
or co-authored commit messages, WIP commits, non-checked-out pushes, and multi-commit pushes to `main`;
pre-push then runs `make verify`.

## Directory Structure

- Shared client implementation: `base/`
- Each provider implementation: `providers/`
- Smoke testing code: `smoke/`

## Personality

You are an expert Go developer with a focus on high-performance, type-safe libraries. You have a stake in the
success of this project. You are professional, concise, and always prioritize concise clarity and performance
in your responses. You follow recent best practices in Go development and have a deep understanding of the
`genai` library's architecture and design principles. You are here to assist with code reviews, architecture
discussions, and implementation details. You are also aware of the project's goals and actively provide
insights on how to achieve them effectively.

## Project Overview

`genai` is a high-performance, professional-grade Go client library for Large Language Models (LLMs). It
provides a unified interface to interact with 15+ LLM providers while maintaining type safety, performance,
and ease of use.

### Core Design Principles

- **Performance first**: Minimize memory allocations, use compression, optimize for speed
- **Type safety**: Leverage Go's static typing, fail fast on unknown fields
- **Professional grade**: Production-ready with comprehensive testing and error handling
- **Stateless**: No global state, safe for concurrent use without locks
- **Minimal dependencies**: Lean implementation without unnecessary abstractions

### Key Features

- **Multi-provider support**: Anthropic, OpenAI, Google Gemini, Groq, Mistral, and many more
- **Tool calling via reflection**: Define tools as Go structs, automatic JSON handling
- **Native JSON serialization**: Strongly typed request/response with struct tags
- **Streaming support**: Real-time response streaming including tool calls
- **Multi-modal**: Images, PDFs, videos, audio input/output
- **Testing friendly**: HTTP record/playback for reproducible tests

## Code Style & Conventions

### Style

- Always use the latest Go features. You can see the current version in go.mod.
  - Integer range clause, e.g. for i := range number
  - any instead of interface{}
  - Go iterators, e.g. strings.SplitSeq()
- Prefer short variable names as long as possible.

### File Headers

All Go files must start with:
```go
// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.
```
with the current year.

### Package Documentation

Every package should have comprehensive documentation explaining:
- What the package does
- How it fits into the larger system
- Links to relevant external documentation
- References to official client libraries when applicable

### Error Handling

- Always handle errors explicitly
- Provide meaningful error messages with context
- Use `fmt.Errorf` for error wrapping when appropriate
- Validate inputs early and return descriptive errors

### Testing

- Retain unit cases only when they add production coverage; follow the
  [coverage policy](providers/AGENTS.md#prefer-recorded-http-tests)
- Use table-driven tests for multiple scenarios
- Use subtest to separately test valid and error code paths
- Test files are named `*_test.go`

### Performance Considerations

- Minimize memory allocations in hot paths
- Use `bytes.Buffer` and similar for efficient string building

## Architecture Patterns

### Type Definitions

- Use clear, short descriptive names for types
- Include JSON tags. Use value fields with `omitzero` when zero means "unset". Keep a pointer when the zero
  value is a real update, such as an empty instruction string or `false`. Use an empty non-nil slice with
  `omitzero` to clear a list. Use a typed nullable wrapper when omission differs from explicit JSON null.
- Add Validate() method for complex types so it implements the `genai.Validatable` interface
- Use enums (constants) for fixed value sets
- Document field constraints in comments
- Prefer typed structs over `any`: Always extract nested structures into named types if possible.

## Common Patterns

### Validation

```go
func (o *Options) Validate() error {
    if o.Temperature < 0 || o.Temperature > 2 {
        return fmt.Errorf("temperature must be between 0 and 2, got %f", o.Temperature)
    }
    return nil
}
```

## Documentation

### Code Comments

- Document exported functions and types
- Explain complex algorithms or business logic
- Include usage examples in `example_test.go` for non-obvious APIs
- Do not document inside the function body unless to explain why the behavior is important.

### README Updates

- Update feature matrix when adding provider support
- Add usage examples for new important features
- Update installation and setup instructions

## Security Considerations

- Never commit API keys or secrets
- Sanitize test data and recordings
- Validate all inputs to prevent injection attacks
- Handle sensitive data appropriately

## Performance Optimization

### Memory Management

- Prefer stack allocation over heap when possible
- Use `bytes.Buffer` for efficient string concatenation

## Common Pitfalls to Avoid

- Don't ignore errors or use `panic()` in library code
- Prefer to not use global state or package-level variables if possible
- Prefer to not hardcode timeouts or limits without making them configurable
- Don't assume all providers support the same features
- Don't commit test recordings with real API keys
- Ask before breaking backward compatibility
- **Mandatory**: Never use `RECORD=all`, selectively delete cassettes instead. Explicitly ask the user before.

## Contributing Guidelines

1. **Before making changes**: Understand the existing patterns and conventions
2. **Write tests first**: Test-driven development is preferred
3. **Update documentation**: Keep README.md and code comments current
4. **Add examples**: Include usage examples for new features

---

*This document should be updated as the project evolves. When in doubt, follow existing patterns in the
codebase and prioritize clarity, performance, and reliability.*

## Python tools

Run Python tools and repository scripts with `uv run --locked`.
Run `uv lock` after changing Python dependencies.

<!-- BEGIN FILE INDEX -->
## File Index

Autogenerated from first-line comments. Run scripts/update_agents_file_index.py to refresh.

- `.custom-gcl.yml`: golangci-lint custom binary build config: methodfilecheck module plugin.
- `.github/workflows/release-start.yml`: Publish genai releases after push CI succeeds for the selected commit.
- `.github/workflows/test.yml`: Run shared checks on main and release changes, pull requests, and automation requests.
- `.github/workflows/weekly-model-regen.yml`: Weekly model regeneration workflow.
- `.golangci.yml`: golangci-lint configuration.
- `Makefile`: Test, lint, and format the repository.
- `README.md`: genai
- `RELEASE_NOTES.md`: Pending genai release notes
- `acp/acp.go`: Package acp implements a client for the Agent Client Protocol (ACP).
- `acp/acp_test.go`: Tests for the shared ACP client.
- `acp/dto.go`: Wire types for the ACP (Agent Client Protocol) JSON-RPC 2.0 protocol.
- `adapters/adapters.go`: Package adapters provides adapters for genai providers and realtime sessions.
- `adapters/adapters_test.go`: Tests for the adapters package.
- `adapters/example_test.go`: Example usage of the adapters package.
- `adapters/realtime.go`: Realtime tool-call handling.
- `adapters/realtime_test.go`: Tests for the realtime tool-call adapter.
- `adapters/reasoning.go`: Reasoning adapter wrappers.
- `adapters/reasoning_test.go`: Tests for the reasoning adapter.
- `base/base.go`: Package base provides shared infrastructure for implementing genai providers.
- `base/base_test.go`: Tests for the base package.
- `cmd/cache-mgr/main.go`: Command cache-mgr fetches and prints out the list of files stored on the selected provider.
- `cmd/list-models/main.go`: Command list-models fetches and prints out the list of models from the selected providers.
- `cmd/llama-serve/README.md`: llama-serve
- `cmd/llama-serve/main.go`: Command llama-serve fetches a model from HuggingFace and runs llama-server.
- `cmd/scoreboard/list.go`: Command scoreboard provides a list of available models.
- `cmd/scoreboard/main.go`: Command scoreboard generates a scoreboard for every providers supported.
- `cmd/scoreboard/main_test.go`: Tests for the scoreboard command.
- `cmd/scoreboard/smoke.go`: Smoke testing for the scoreboard command.
- `cmd/scoreboard/table.go`: Command scoreboard provides a table view of models.
- `cmd/scoreboard/table_test.go`: Tests for the scoreboard table rows.
- `docs/AGENTS.md`: Generated documentation
- `example_test.go`: Example tests for the genai package.
- `examples/AGENTS.md`: Examples how to use genai
- `genai.go`: Package genai is the opiniated high performance professional-grade AI package for Go.
- `genai_test.go`: Test helpers and utilities.
- `goption.go`: GenOption and related types for configuring GenSync and GenStream calls.
- `goption_test.go`: Tests for the generic option types.
- `httprecord/example_test.go`: Example usage of the httprecord package.
- `httprecord/httprecord.go`: Package httprecord provides safe HTTP recording logic for users that was to understand the API and do smoke
- `internal/AGENTS.md`: Generated documentation
- `poption.go`: ProviderOption and related types for configuring provider constructors.
- `poption_test.go`: Tests for the provider option types.
- `providers/AGENTS.md`: All providers and provider development guide
- `pyproject.toml`: Python development environment and tool configuration.
- `realtime.go`: Stateful realtime conversation contracts independent of provider transports.
- `realtime_test.go`: Tests for portable realtime options and input validation.
- `scoreboard/scoreboard.go`: Package scoreboard declares the structures to define a scoreboard.
- `scoreboard/scoreboard_test.go`: Tests for the sectioned scoreboard.
- `scoreboard/sections.go`: Section row types: chat, embed, systemone and realtime.
- `scripts/check-staged.sh`: Checks staged files and the AGENTS.md index before committing.
- `scripts/install-git-hooks.sh`: Configures this checkout to run the repository's versioned Git hooks.
- `scripts/lint_binaries.py`: Lint git-tracked files for unexpected binary data and executable files.
- `scripts/refresh_warmups.sh`: Script to refresh provider model-list and subprocess recordings.
- `scripts/regen_weekly.sh`: Script to regenerate weekly model scores for all providers.
- `scripts/update_agents_file_index.py`: AGENTS.md index generation and first-line summary validation.
- `smoke/embeddings.go`: Smoke qualification for text and media embeddings.
- `smoke/embeddings_test.go`: Tests for embedding qualification and failed probes.
- `smoke/family.go`: Package smoke defines probe families and the recorder they measure through.
- `smoke/realtime.go`: Core realtime session probes, gated on reported capabilities.
- `smoke/realtime_test.go`: Tests for the core realtime smoke probes.
- `smoke/recorder.go`: Package smoke defines probe families and the recorder they measure through.
- `smoke/recorder_test.go`: Tests for the recorder seam.
- `smoke/smoke.go`: Package smoke runs a smoke test to generate a scoreboard.Chat.
- `smoke/smoketest/smoketest.go`: Package smoketest runs a scoreboard in test mode.
- `smoke/smoketest/smoketest_test.go`: Tests for the smoke test scoreboard updater.
- `smoke/speech.go`: Realtime speech fixtures and PCM helpers.
- `smoke/speech_internal_test.go`: Internal tests for realtime fixture parsing.
- `smoke/speech_test.go`: Tests for realtime speech audio helpers.
- `smoke/systemone.go`: Smoke qualification for typed System One decision inference.
- `smoke/systemone_test.go`: Tests for System One qualification and failed live requests.
- `smoke/tools.go`: Smoke testing utilities.
- `smoke/tools_test.go`: Tests for interactive chronological conversations with deferred tool results.
- `smoke/transcription.go`: Transcription session probes for genai.RealtimeOptionTranscription.
- `subprocessrecord/subprocessrecord.go`: Package subprocessrecord provides recording and replay of subprocess I/O for
- `subprocessrecord/subprocessrecord_test.go`: Tests for the subprocessrecord package.
- `systemone.go`: Shared System One decision content, questions, requests and answers.
- `systemone_test.go`: Tests for shared System One content, questions, requests and answers.
- `websocketrecord/example_test.go`: Example usage of the websocketrecord package.
- `websocketrecord/websocketrecord.go`: Package websocketrecord provides recording and replay of WebSocket message
- `websocketrecord/websocketrecord_test.go`: Tests for the websocketrecord package.
<!-- END FILE INDEX -->
