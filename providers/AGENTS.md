# All providers and provider development guide

When investigating a feature or doing gap analysis compared to an official SDK, first do a git clone to
investigate more efficiently. Only then look at the online documentation to confirm if needed.

## Implementing a New Provider

1. **Create package structure**:
   ```
   providers/newprovider/
   ├── client.go          # Main client implementation
   ├── client_test.go     # Unit tests
   └── testdata/          # Recorded HTTP interactions
   ```

2. **Implement required interfaces**: For a new `Client`, implement the relevant interfaces from the `genai`
   package that start with `Provider`. Use go doc to get the up to date list. Ensure that the provider
   implements all necessary methods for the interfaces it claims to support.

3. **Handle provider-specific features**:
   - Map genai types to provider-specific API structures
   - Implement proper error handling for rate limits, auth, etc
   - Support streaming if the provider offers it
   - Handle provider-specific limitations gracefully
   - Implement `Raw` suffix methods for raw API access

### Provider DTOs

Source wire, config, and launch-patch DTOs from a stable released tag of the official SDK or provider
source (skip `-alpha`, `-beta`, and `-rc` prerelease tags unless explicitly requested). Record the
repository, tag, and commit in the file header. Provide typed structs for known payloads and typed
string enums for known identifiers, while keeping extensible payload fields open (e.g. `any`) so
callers can pass upstream types genai has not modeled yet.

### CLI provider options

CLI providers (antigravity, claudecode, codex, dsh, opencode, pi) take process settings
through a package-level `ProviderOption` passed to `New(ctx, ...)`. Per-call thinking uses the shared
`genai.EffortLevel` and `genai.ReasoningOutput` options. Keep native effort enums in DTO files and map
shared levels explicitly to supported native values.
OpenCode also supports per-call `Mode`.

- `DangerouslySkipPermissions bool`: approve every tool permission request. The default rejects or fails
  them.
- `Skills bool`: enable skill and slash-command expansion. The default disables it.
- `ExtraArgs []string`: appended after the provider's arguments. `Validate` rejects the flags that drive the
  protocol with `msgutil.CheckExtraArgs`.

Omit a field the CLI cannot honor. Keep CLI-specific settings (`Mode`, `Sandbox`, `Tools`) as extra fields.

### Authentication

- Support environment variables for API keys
- Handle different auth mechanisms (API key, OAuth, etc.)
- Provide clear error messages for auth failures

### Feature Support

- Clearly document which features each provider supports
- Use the feature matrix in README.md as reference
- Implement graceful degradation for unsupported features

## Testing

### Prefer recorded HTTP tests

Provider tests primarily use recorded HTTP interactions. Add coverage through the existing recording tests
before adding unit tests. Keep a unit test case only when it adds measured production code coverage beyond
the recording tests and the other retained unit tests. Prefer extending an existing test with the necessary
case instead of adding another test function.

Apply this rule to individual subtests and table entries, not just top-level test functions. Compare coverage with and
without each candidate against the combined retained suite, including imported production packages with
`-coverpkg=github.com/maruel/genai/...`. Remove redundant cases sequentially so mutually redundant tests are not all
deleted. Assertions about different values or JSON fields alone do not justify cases that add no production coverage.
Exception: keep a case that adds no measured coverage when it is the only test of a required behavior that no recording
reaches, such as an opt-out, a limit or a no-retry rule; name that behavior in the case's first comment line. Coverage
is evidence of execution, not proof of correct assertions; retained cases must also verify the behavior on their
additional paths. Fixture-integrity checks protect the recording tooling and remain separate from this library unit-test
cutoff.

### No child processes

Mandatory: tests must not start child processes unless `RECORD` is set. CLI provider tests replay
`.ndjson` fixtures through `internaltest.NewSubprocessRecorder`; outside `RECORD` mode a missing fixture
fails the call instead of launching the CLI. Do not test exec plumbing by re-executing the test binary or
by placing fake executables on `PATH`.

### Test Data Management

- Store test data in `testdata/` directories
- Use descriptive filenames for test cases
- Include both positive and negative test cases
- Keep test data minimal but comprehensive

### HTTP Recording

- Use package internal/internaltest for HTTP recording, it sanitizes sensitive data (API keys, personal info)
- Update recordings when API changes
- Test both success and error scenarios
- Mandatory: **NEVER** create or manually edit recording files under `testdata/`, including cassette YAML
  files and subprocess `.ndjson` recordings. Regenerate them through the appropriate recorder with
  `RECORD=failure_only go test`. The cassette matcher compares requests byte-for-byte (body, headers,
  content-length, proto), and hand-crafted recordings are fragile and unreliable.
- When tests fail due to stale or missing cassettes, re-record them with
  `RECORD=failure_only go test ./<directory>`. **Always default to `RECORD=failure_only`** (only re-records
  failed cassettes). For surgical re-recording, delete the specific cassette files that need updating, then
  run `RECORD=failure_only go test ./<directory>`.
- Use `-run` to scope recording to specific tests.
- A realtime scenario also stores its probe outcomes (passed, skipped or failed, with the reason) in
  `Realtime-probes.json` beside its `Realtime-*.ndjson` sessions. A replay fails when an outcome differs.
  The run that records a session rewrites the file. When a code change alters an outcome while the sessions
  still replay, delete only that file, rerun with `RECORD=failure_only` and review the diff.
- When recording smoketests against live APIs, run fewer models at a time (use `-run`) to avoid exceeding
  the default 10-minute `go test` timeout. Reasoning models in particular can generate tens of thousands
  of tokens per test, making a full recording run take 20+ minutes.

### Smoke Testing with Automatic Scoreboard Updates

The smoke test framework supports automatic updating of `scoreboard.json` files when test results change.
This is particularly useful when provider capabilities evolve.

- **Unit tests**: Test individual functions and methods
- **Smoke tests**: Test against live services with recorded traces
- **Functionality tests**: Test provider capabilities systematically

### Editing scoreboard.json

For most hosted providers, keep one SOTA (gold), one Good (silver), and one Cheap (bronze) tested scenario for
each supported output modality. Good should be the balanced default model: cheaper or lower latency than SOTA,
but more capable than Cheap. Only omit a tier when the provider does not expose a distinct model for that
modality, and document the reason in the scenario comments or provider notes.

You may manually edit the **metadata fields** in `scoreboard.json`: `country`, `dashboardURL`, and
`warnings`. These are not derived from tests and can be corrected directly.

You may also move a model between tested and untested scenarios, or set the SOTA/Good/Cheap tier metadata. For
example, move a model from the untested bucket into a tested scenario when you know it shares capabilities with
the models already there, promote a balanced model to Good, or move it back to untested when recordings are
stale. After any such change, re-run the tests to validate.

**DO NOT manually edit the model feature data** (the `scenarios` array with model capabilities, supported
modalities, etc.) **or use `jq` to update it.** Always use `go test -update-scoreboard` instead:

```bash
go test ./providers/<provider> -update-scoreboard
```

The test framework automatically discovers models, records interactions, and updates the scoreboard correctly.

After updating any `scoreboard.json`, run `go generate ./...` to regenerate the documentation files (e.g.
`docs/*.md`).

### Add a new model to scoreboard.json

1. Confirm that fresh model discovery lists the model. Refresh the CLI model cache when needed.
2. Remove the model from its untested scenario. Add a separate scenario with an empty `GenSync`,
   `GenStream`, or `SystemOne` marker. Use `SystemOne` for typed decision models. Set `reason` when testing reasoning:

   ```json
   {
     "models": ["provider/model-id"],
     "reason": true,
     "GenSync": {}
   }
   ```

   The empty marker requests qualification. Do not copy capability fields or add a temporary `Qualify`
   option to `client_test.go`. Use one model per scenario to test each model.
3. Record and generate its capabilities:

   ```bash
   RECORD=failure_only go test ./providers/<provider> -timeout=60m -update-scoreboard
   ```

   Inspect the generated scenario and recordings. Set tier metadata only after qualification succeeds.
4. Run `go generate ./...`, then `go test ./providers/<provider>` to verify playback.

## TODO

- When updating a provider's `Warmup.yaml` (model list), always verify that the SOTA/Good/Cheap model
  selection logic (`selectBestTextModel`, `selectBestImageModel`, etc.) resolves to the correct latest
  models. New models regularly become available and the selection logic must match.

<!-- BEGIN FILE INDEX -->
## File Index

Autogenerated from first-line comments. Run scripts/update_agents_file_index.py to refresh.

- `alibaba/AGENTS.md`: Alibaba Cloud (DashScope / Model Studio)
- `alibaba/client.go`: Package alibaba implements a client for the Alibaba Cloud DashScope API (Model Studio).
- `alibaba/client_test.go`: Tests for the Alibaba provider client.
- `alibaba/docs/WEBRTC.md`: Alibaba Qwen realtime over WebRTC: Live has a server control connection, the others need a client relay
- `alibaba/dto.go`: Wire types for the Alibaba Cloud DashScope OpenAI-compatible chat API.
- `alibaba/example_test.go`: Example usage of the Alibaba provider.
- `alibaba/live.go`: Qwen-Audio-Live full-duplex sessions, controlled over a WebSocket.
- `alibaba/live_dto.go`: Wire types for Qwen-Audio-Live session setup and conversation events.
- `alibaba/live_peer.go`: Qwen-Audio-Live WebRTC peers: the server sends the client's offer over the WebSocket that then controls the session.
- `alibaba/live_peer_test.go`: Tests Qwen-Audio-Live WebRTC peers against a scripted control WebSocket, without credentials.
- `alibaba/realtime.go`: Qwen-Audio-Realtime conversation sessions over WebSocket.
- `alibaba/realtime_dto.go`: Wire types for Qwen-Audio-Realtime setup and conversation events.
- `alibaba/realtime_test.go`: Tests session behavior beyond the Qwen Audio realtime recordings.
- `anthropic/AGENTS.md`: Anthropic
- `anthropic/client.go`: Package anthropic implements a client for the Anthropic API, to use Claude.
- `anthropic/client_test.go`: Tests for the Anthropic provider client.
- `anthropic/dto.go`: Wire types for the Anthropic Messages API.
- `anthropic/dto_test.go`: Tests for Anthropic response DTOs.
- `anthropic/example_test.go`: Example usage of the Anthropic provider.
- `antigravity/AGENTS.md`: Antigravity CLI Provider
- `antigravity/client.go`: Package antigravity implements a genai provider backed by the Google
- `antigravity/client_test.go`: Tests for the Antigravity CLI provider client.
- `antigravity/dto.go`: Wire types for the Antigravity CLI stream-json protocol and error diagnostics.
- `antigravity/internal/extracttypes/check.go`: Comparison of the agy tool argument structs with the genai tool inputs.
- `antigravity/internal/extracttypes/main.go`: Command extracttypes prints the struct types, with field tags, embedded in a stripped Go binary.
- `baseten/AGENTS.md`: Baseten
- `baseten/client.go`: Package baseten implements a client for the Baseten inference API.
- `baseten/client_test.go`: Tests for the Baseten provider client.
- `baseten/dto.go`: Wire types for the Baseten inference API (OpenAI-compatible chat completions).
- `baseten/example_test.go`: Example usage of the Baseten provider.
- `bfl/AGENTS.md`: Black Forest Labs
- `bfl/client.go`: Package bfl implements a client for Black Forest Labs API.
- `bfl/client_test.go`: Tests for the Black Forest Labs provider client.
- `bfl/dto.go`: Wire types for the Black Forest Labs REST API.
- `cerebras/AGENTS.md`: Cerebras
- `cerebras/client.go`: Package cerebras implements a client for the Cerebras API.
- `cerebras/client_test.go`: Tests for the Cerebras provider client.
- `cerebras/dto.go`: Wire types for the Cerebras chat completion API.
- `cerebras/dto_test.go`: Tests for Cerebras provider DTOs.
- `cerebras/example_test.go`: Example usage of the Cerebras provider.
- `claudecode/AGENTS.md`: Claude Code Provider
- `claudecode/client.go`: Package claudecode implements a genai provider backed by the Claude Code CLI.
- `claudecode/client_test.go`: Tests for the Claude Code provider client.
- `claudecode/docs/TODO.md`: Future Enhancements
- `claudecode/dto.go`: Wire types for the Claude Code NDJSON streaming protocol.
- `claudecode/extract_schema.py`: Check Claude Code Go DTOs against the published TypeScript SDK.
- `claudecode/internal_test.go`: Internal tests for the Claude Code provider.
- `claudecode/test_extract_schema.py`: Regression tests for the released Claude SDK schema checker.
- `cloudflare/AGENTS.md`: Cloudflare Workers AI
- `cloudflare/client.go`: Package cloudflare implements a client for the Cloudflare AI API.
- `cloudflare/client_test.go`: Tests for the Cloudflare Workers AI provider client.
- `cloudflare/dto.go`: Wire types for the Cloudflare Workers AI REST API.
- `cloudflare/example_test.go`: Example usage of the Cloudflare Workers AI provider.
- `cloudflare/systemone.go`: Hosted CLEF System One requests, inline images and response validation.
- `cloudflare/systemone_test.go`: Tests for hosted Cloudflare CLEF decisions and schema limits.
- `codex/AGENTS.md`: Codex CLI Provider
- `codex/client.go`: Package codex implements a genai provider backed by the Codex CLI.
- `codex/client_test.go`: Tests for the Codex provider client.
- `codex/dto.go`: Wire types for the Codex CLI app-server JSON-RPC 2.0 protocol.
- `codex/example_test.go`: Example usage of the Codex provider.
- `codex/internal_test.go`: Internal tests for the Codex provider.
- `cohere/AGENTS.md`: Cohere
- `cohere/client.go`: Package cohere implements a client for the Cohere API.
- `cohere/client_test.go`: Tests for the Cohere provider client.
- `cohere/dto.go`: Wire types for the Cohere chat and audio transcription APIs.
- `cohere/dto_test.go`: Tests for Cohere thinking request conversion.
- `cohere/example_test.go`: Example usage of the Cohere provider.
- `deepseek/AGENTS.md`: DeepSeek
- `deepseek/client.go`: Package deepseek implements a client for the DeepSeek API.
- `deepseek/client_test.go`: Tests for the DeepSeek provider client.
- `deepseek/dto.go`: Wire types for the DeepSeek chat completion API.
- `deepseek/example_test.go`: Example usage of the DeepSeek provider.
- `dsh/AGENTS.md`: DeepSeek Harness CLI Provider
- `dsh/client.go`: Package dsh implements a genai provider backed by the DeepSeek
- `dsh/client_test.go`: Tests for the DeepSeek Harness provider client.
- `dsh/dto.go`: Native DeepSeek Harness ACP effort values and profile patch entries.
- `dsh/example_test.go`: Example usage of the DeepSeek Harness provider.
- `dsh/internal/checktools/main.go`: Command checktools compares the dsh tool parameters declared in a DeepSeek
- `example_test.go`: Example tests for the providers package.
- `gemini/AGENTS.md`: Google Gemini
- `gemini/client.go`: Package gemini implements a client for Google's Gemini API.
- `gemini/client_test.go`: Tests for the Gemini provider client.
- `gemini/docs/WEBRTC.md`: Gemini Live Interactions over WebRTC: tools and context ride the client's data channel
- `gemini/docs/analysis.md`: Gemini Provider: Current State Analysis
- `gemini/docs/improvement_plan.md`: Gemini Provider: Improvement Plan
- `gemini/docs/official_sdk_comparison.md`: Official Google Go SDK vs providers/gemini: Gap Analysis
- `gemini/docs/vertex_ai.md`: Vertex AI API Investigation
- `gemini/dto.go`: Wire types for the Google Gemini REST API.
- `gemini/dto_live_interactions.go`: Wire types for Gemini Live Interactions, the WebSocket transport of gemini-live-duplex-1.
- `gemini/dto_realtime.go`: Wire types for the Google Gemini Live API.
- `gemini/dto_realtime_test.go`: Tests for Gemini Live server message decoding.
- `gemini/dto_speech.go`: Wire types for Gemini Interactions speech, sourced from github.com/googleapis/go-genai
- `gemini/dto_test.go`: Tests for Gemini provider json schema.
- `gemini/dto_voices.go`: Wire types for Gemini voice catalog queries and metadata.
- `gemini/example_test.go`: Example usage of the Gemini provider.
- `gemini/live_interactions.go`: Gemini Live Interactions sessions for full-duplex models.
- `gemini/live_interactions_test.go`: Tests Gemini Live Interactions sessions against a scripted WebSocket peer.
- `gemini/live_peer.go`: Gemini Live Interactions WebRTC peers: the server creates the interaction, posts the client's offers and controls it over the relayed events channel.
- `gemini/live_peer_test.go`: Tests Gemini Live Interactions WebRTC peers against a scripted HTTP server and a fake relay, without credentials.
- `gemini/realtime.go`: Gemini Live sessions and normalized realtime event translation.
- `gemini/realtime_test.go`: Tests Gemini Live against a scripted WebSocket peer, without credentials.
- `gemini/speech.go`: Dedicated Gemini transcription and streamed text-to-speech through Interactions.
- `gemini/systemone.go`: Gemini decision requests, sourced from github.com/googleapis/go-genai v1.80.0
- `gemini/transcription.go`: Dedicated Gemini Live transcription with provisional and committed segments.
- `gemini/transcription_test.go`: Tests dedicated live-ASR clients against native WebSocket peers.
- `groq/AGENTS.md`: Groq
- `groq/client.go`: Package groq implements a client for the Groq API.
- `groq/client_test.go`: Tests for the Groq provider client.
- `groq/dto.go`: Wire types for the Groq chat completions REST API.
- `groq/example_test.go`: Example usage of the Groq provider.
- `huggingface/AGENTS.md`: Hugging Face
- `huggingface/client.go`: Package huggingface implements a client for the HuggingFace serverless
- `huggingface/client_test.go`: Tests for the HuggingFace provider client.
- `huggingface/dto.go`: Wire types for the HuggingFace serverless inference chat completion API.
- `huggingface/dto_test.go`: Tests for HuggingFace provider DTOs.
- `huggingface/example_test.go`: Example usage of the HuggingFace provider.
- `llamacpp/AGENTS.md`: Llama.cpp Provider
- `llamacpp/audio.go`: Speech generation and server property wire types.
- `llamacpp/audio_test.go`: Tests for speech request validation.
- `llamacpp/client.go`: Package llamacpp implements a client for llama-server native APIs.
- `llamacpp/client_test.go`: Tests for the llama.cpp provider client.
- `llamacpp/dto.go`: Wire types for the llama-server native API.
- `llamacpp/dto_realtime.go`: llama.cpp realtime wire types for the OpenAI-compatible conversation protocol.
- `llamacpp/dto_realtime_test.go`: Tests for llama.cpp realtime wire types.
- `llamacpp/dto_test.go`: Tests for llama.cpp provider DTOs.
- `llamacpp/example_test.go`: Example usage of the llama.cpp provider.
- `llamacpp/llamacppsrv/command_other.go`: Subprocess creation on platforms without Windows console allocation.
- `llamacpp/llamacppsrv/command_windows.go`: Windows subprocess creation without a console window.
- `llamacpp/llamacppsrv/config_test.go`: Tests for managed server configuration.
- `llamacpp/llamacppsrv/example_test.go`: Example usage of the llama.cpp server helper.
- `llamacpp/llamacppsrv/llamacppsrv.go`: Package llamacppsrv downloads llama.cpp executables and starts llama-server.
- `llamacpp/llamacppsrv/llamacppsrv_test.go`: Tests for llamacppsrv.
- `llamacpp/realtime.go`: llama.cpp realtime setup, session ownership and error handling.
- `llamacpp/realtime_internal_test.go`: Tests llama.cpp realtime session error paths with scripted peers.
- `llamacpp/realtime_test.go`: Scripted native audio peers for llama.cpp realtime tests.
- `llamacpp/systemone_test.go`: Tests for the llama.cpp System One decision API.
- `llamacpp/transcription.go`: Dedicated live transcription through llama.cpp's streaming audio encoder,
- `llamacpp/transcription_test.go`: Tests dedicated live-ASR clients and sessions against native WebSocket peers.
- `mistral/AGENTS.md`: Mistral Provider
- `mistral/client.go`: Package mistral implements a client for the Mistral API.
- `mistral/client_test.go`: Tests for the Mistral provider client.
- `mistral/dto.go`: Wire types for the Mistral chat completions API.
- `mistral/dto_test.go`: Tests for Mistral provider DTOs.
- `mistral/example_test.go`: Example usage of the Mistral provider.
- `mistral/realtime.go`: Realtime transcription sessions over Mistral's WebSocket API.
- `mistral/realtime_dto.go`: Wire types for the Mistral realtime transcription WebSocket API.
- `moss/AGENTS.md`: MOSS (MOSI)
- `moss/client.go`: Package moss implements a client for MOSI's MOSS-Live full-duplex realtime voice API.
- `moss/client_test.go`: Tests for the MOSS provider client against recorded realtime sessions.
- `moss/docs/WEBRTC.md`: MOSS Live over WebRTC: server-issued grants, client-held control
- `moss/playback.go`: Playback record of MOSS-Live WebRTC sessions: tells MOSS which speech the client played, from the client's receiver counters.
- `moss/realtime.go`: MOSS-Live full-duplex conversation sessions over a WebSocket or a WebRTC client's relayed data channels.
- `moss/realtime_dto.go`: Wire types for MOSS-Live realtime session setup and conversation events.
- `moss/realtime_peer.go`: MOSS-Live WebRTC peers: the server obtains a grant, posts the client's offer and controls the session over the relayed data channels.
- `moss/realtime_peer_test.go`: Tests MOSS-Live WebRTC peers against scripted RTC endpoints and a scripted client relay, and their playback record against a trace of MOSS's browser SDK.
- `moss/realtime_test.go`: Tests MOSS-Live sessions against a scripted WebSocket peer.
- `ollama/AGENTS.md`: Ollama Provider
- `ollama/audio.go`: Audio endpoint requests and streamed response handling.
- `ollama/audio_test.go`: Tests for audio endpoint parameter validation and transport failures.
- `ollama/client.go`: Package ollama implements a client for the Ollama API.
- `ollama/client_test.go`: Tests for the Ollama provider client.
- `ollama/dto.go`: Wire types for the Ollama chat API.
- `ollama/dto_test.go`: Tests for native Ollama embedding input shapes and validation.
- `ollama/example_test.go`: Example usage of the Ollama provider.
- `ollama/ollamasrv/example_test.go`: Example usage of the Ollama server helper.
- `ollama/ollamasrv/ollamasrv.go`: Package ollamasrv downloads and starts ollama directly from GitHub releases.
- `ollama/systemone.go`: Native Ollama System One request conversion and validation.
- `ollama/systemone_test.go`: Tests for native Ollama System One decisions and inline images.
- `openaibase/client.go`: Shared OpenAI-compatible client operations and DTOs.
- `openaibase/client_test.go`: Tests for the shared OpenAI-compatible client operations.
- `openaibase/docs/WEBRTC.md`: OpenAI Realtime over WebRTC: the server signals and controls the call over a sideband
- `openaibase/dto.go`: Package openaibase contains shared types and client operations used by the
- `openaibase/dto_realtime.go`: OpenAI GA realtime wire types.
- `openaibase/dto_realtime_test.go`: Tests for OpenAI realtime session update wire types.
- `openaibase/dto_test.go`: Tests for shared OpenAI embedding wire unions and validation.
- `openaibase/realtime.go`: OpenAI GA realtime session engine and correlation.
- `openaibase/realtime_peer.go`: OpenAI Realtime WebRTC peers: the server posts the client's offer and controls the call over a sideband.
- `openaibase/realtime_peer_test.go`: Tests OpenAI Realtime WebRTC peers against a scripted HTTP and sideband server, without credentials.
- `openaibase/realtime_session.go`: OpenAI realtime session setup shared by the Chat and Responses clients.
- `openaibase/realtime_session_test.go`: Tests for OpenAI realtime session options, setup validation, and provider events.
- `openaibase/realtime_transcription.go`: OpenAI GA realtime transcription sessions as genai.RealtimeSession.
- `openaibase/realtime_transcription_test.go`: Tests for OpenAI transcription session paths the recorded smoke probe never takes.
- `openaichat/AGENTS.md`: OpenAI Chat Provider
- `openaichat/client.go`: Package openaichat implements a client for the OpenAI Chat Completion API.
- `openaichat/client_test.go`: Tests for the OpenAI Chat provider client.
- `openaichat/dto.go`: Wire types for the OpenAI Chat Completion and related APIs.
- `openaichat/dto_test.go`: Tests for OpenAI Chat provider DTOs.
- `openaichat/example_test.go`: Example usage of the OpenAI Chat provider.
- `openaicompatible/AGENTS.md`: OpenAI Compatible Provider
- `openaicompatible/client.go`: Package openaicompatible implements a lenient client for "OpenAI-compatible" providers.
- `openaicompatible/client_test.go`: Tests for the OpenAI-compatible provider client.
- `openaicompatible/dto.go`: Wire types for the OpenAI-compatible chat completion API.
- `openaicompatible/dto_test.go`: Tests for OpenAI-compatible tool calling wire types.
- `openairesponses/AGENTS.md`: OpenAI Responses Provider
- `openairesponses/client.go`: Package openairesponses implements a client for the OpenAI Responses API.
- `openairesponses/client_internal_test.go`: Tests for client_internal.go
- `openairesponses/client_test.go`: Tests for the OpenAI Responses provider client.
- `openairesponses/codex.go`: Codex subscription authentication and request policy for Responses.
- `openairesponses/codex_auth.go`: File-backed Codex credential loading and OAuth renewal.
- `openairesponses/codex_internal_test.go`: Tests Codex file credentials, renewal, confinement, and terminal events.
- `openairesponses/codex_test.go`: Tests direct Codex authentication through the existing Responses provider.
- `openairesponses/docs/WEBRTC.md`: GPT-Live over WebRTC: the server signals, attaches a sideband and locks the client channel
- `openairesponses/docs/gap_analysis.md`: OpenAI Responses API: Gap Analysis & Improvement Plan
- `openairesponses/dto.go`: Wire types for the OpenAI Responses and shared OpenAI API endpoints.
- `openairesponses/dto_live.go`: OpenAI Live (/v1/live/sessions) wire types.
- `openairesponses/live.go`: OpenAI GPT-Live full-duplex sessions over /v1/live/sessions.
- `openairesponses/live_peer.go`: GPT-Live WebRTC peers: the server posts the client's offer and controls the session over a sideband.
- `openairesponses/live_peer_test.go`: Tests GPT-Live WebRTC peers against a scripted HTTP and sideband server, without credentials.
- `openairesponses/live_test.go`: Tests GPT-Live sessions against a scripted WebSocket peer, without credentials.
- `openairesponses/websocket.go`: WebSocket support for the OpenAI Responses API.
- `openairesponses/websocket_test.go`: Tests for websocket.go
- `opencode/AGENTS.md`: OpenCode Package
- `opencode/client.go`: Package opencode implements a genai provider backed by the OpenCode CLI.
- `opencode/client_test.go`: Tests for the OpenCode provider client.
- `opencode/dto.go`: OpenCode ACP session option values, tool inputs, and task-tool metadata.
- `opencode/dto_test.go`: Tests for the OpenCode tool payloads.
- `opencode/example_test.go`: Example usage of the OpenCode provider.
- `openrouter/AGENTS.md`: OpenRouter Provider
- `openrouter/client.go`: Package openrouter implements a client for the OpenRouter API.
- `openrouter/client_test.go`: Tests for the OpenRouter provider client.
- `openrouter/dto.go`: Wire types for the OpenRouter chat completion API.
- `openrouter/dto_test.go`: Tests for the OpenRouter wire types.
- `pi/AGENTS.md`: Pi Coding Agent Provider
- `pi/client.go`: Package pi implements a genai provider backed by the Pi coding agent CLI.
- `pi/client_test.go`: Tests for the Pi provider client.
- `pi/dto.go`: Wire types for Pi's custom JSONL protocol over stdin/stdout.
- `pi/dto_test.go`: Tests for the Pi wire types.
- `pollinations/AGENTS.md`: Pollinations Provider
- `pollinations/client.go`: Package pollinations implements a client for the Pollinations API.
- `pollinations/client_test.go`: Tests for the Pollinations provider client.
- `pollinations/dto.go`: Wire types for the Pollinations chat completion API.
- `pollinations/dto_test.go`: Tests for the Pollinations wire types.
- `pollinations/example_test.go`: Example usage of the Pollinations provider.
- `providers.go`: Package providers is the root of all standard providers.
- `providers_test.go`: Tests for the provider registry.
- `systemone_test.go`: Tests for the shared decision API across supported providers.
- `togetherai/AGENTS.md`: Together AI Provider
- `togetherai/client.go`: Package togetherai implements a client for the Together.ai API.
- `togetherai/client_test.go`: Tests for the TogetherAI provider client.
- `togetherai/dto.go`: Wire types for the Together.ai chat completions, image generation, and models REST API.
- `togetherai/dto_test.go`: Tests for Together AI provider DTOs.
- `togetherai/example_test.go`: Example usage of the TogetherAI provider.
- `typesafe/AGENTS.md`: TypeSafe AI
- `typesafe/client.go`: Package typesafe implements a client for the TypeSafe System One API, to use Jev.
- `typesafe/client_test.go`: Tests for the TypeSafe provider client.
- `typesafe/dto.go`: Wire types for the TypeSafe System One API.
- `typesafe/example_test.go`: Example usage of the TypeSafe provider.
- `xiaomi/AGENTS.md`: Xiaomi MiMo
- `xiaomi/client.go`: Package xiaomi implements a client for the Xiaomi MiMo platform API.
- `xiaomi/client_test.go`: Tests for the Xiaomi MiMo provider client.
- `xiaomi/dto.go`: Wire types for the Xiaomi MiMo OpenAI-compatible chat completion API.
<!-- END FILE INDEX -->
