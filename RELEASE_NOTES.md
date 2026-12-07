# Pending genai release notes

- Anthropic's `ListModels`, `ListBatches`, and `FileList` now follow all pages.
  The raw batch and file list methods still return the first page.
- Anthropic exposes automatic prompt caching and TTL through
  `GenOptionText.CacheControl`. Raw requests also expose cache diagnostics, inference
  speed and tool settings. Use `anthropic.WithBeta` to opt a request into additional
  API betas. Token counting now sends the web-fetch beta header when fetch is
  enabled. Context-window exhaustion maps to `genai.FinishedLength`.
  Raw responses expose file expiration and scope and additional batch metadata.
- Gemini's `ModelSOTA`, `ModelGood` and `ModelCheap` text tiers select
  `gemini-4-neon`, `gemini-4-carbon` and `gemini-4-hydrogen` instead of
  `gemini-pro-latest`, `gemini-flash-latest` and `gemini-flash-lite-latest`.
  Pass `ProviderOptionModel` with the old ID to keep it.
- Gemini supports `gemini-decision-1` through `SystemOne`. Select the model
  explicitly. Docs accepts inline audio, images, PDFs and video. JSON object
  and array states, instructions and criteria are sent as JSON text.
  `Client.SystemOneRaw` exposes the native `/v1beta/decisions` request.
- Gemini decodes `continuationToken` on response candidates.
- Gemini supports `gemini-4-live` through `ConnectRealtime`. Its default is
  the fast mode of `gemini-3.8-live`; `EffortOff` and `EffortMinimal` keep it.
  `EffortLow`, `EffortMedium` and `EffortHigh` enable thinking and declare
  tools `NON_BLOCKING`, as `gemini-3.8-live-extended-thinking` does.
- `gemini.LiveTools.Init` is removed: the tool behavior depends on the
  session's thinking level. Call `LiveTools.From` with a
  `LiveFunctionBehavior`.
- Alibaba now supports `qwen-audio-3.1-realtime-flash` through
  `ConnectRealtime`, with streaming audio, transcripts, interruption, and
  tool calling. Select the model explicitly and use a Singapore
  (`DASHSCOPE_API_KEY_INTL`) or Beijing (`DASHSCOPE_API_KEY_CN`) key.
- `llama-serve` now downloads llama.cpp v1.1.1 by default. Use
  `-version v1.0.0` to keep using the previous release.
- The llama.cpp client decodes v1.1.1 model and server metadata and exposes
  named tool selection, speech controls, transcription prompts, and native
  System One media attachments on compatible models.
- OpenAI (`openaibase`, `openaichat`, `openairesponses`) DTOs are updated
  against `openai-go` v4.3.0: `ServiceTier` adds `scale`, `priority`, `fast`,
  and `ultrafast`; `GenDoc` now uses the response `output_format` extension and
  reports image token usage; `openaichat.GenOptionText` adds `PromptCacheKey`,
  `PromptCacheRetention`, `SafetyIdentifier`, and `Verbosity`;
  `openairesponses.GenOptionText` adds `PromptCacheKey`, `PromptCacheRetention`,
  `SafetyIdentifier`, `Metadata`, `MaxToolCalls`, `Verbosity`, `Store`, and
  `Include`; `openairesponses.Client` exposes `FileAdd`, `FileGet`, `FileDel`,
  and `FilesListRaw`; and `openaichat.Logprobs.Refusal` and
  `openairesponses.Response.Moderation` / MCP & code-interpreter stream event
  constants are fixed.
