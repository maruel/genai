# Pending genai release notes

- claudecode tracks Claude Code 2.1.358. `OutputUserMsg` gains
  `LocalCommandRun`, `CommandWire` gains `Source`, `RateLimitInfo` gains
  `UsageScopes`, system messages gain `UsageLimit` for a retry that waits for a
  usage limit, and hook inputs gain `Attachments`. `ToolResultMetadata` gains
  `WriteKind` and `Parts`; tasks gain `WakesOnMessage`.
- anthropic reads whether thinking can be disabled from the Models API.
  `genai.EffortOff` now requests adaptive thinking at low effort, instead of
  failing with HTTP 400, on models that cannot disable thinking, such as
  Opus 5.5 and Fable 5.1.
- mistral decodes `speaker_id_vocab_size` and the OpenAI-compatible model list
  decodes `first_id`, `last_id`, and `has_more`, so model discovery works again.
- anthropic selects Opus 5.6 as the SOTA model and Sonnet 5.6 as the Good
  model. Both are qualified in the scoreboard with reasoning.
- smoke reports `MaxTokens` as supported when hidden reasoning consumes the
  whole token budget.
- anthropic adds `ThinkingBetweenTools`. `genai.EffortOff` uses it to stop
  Sonnet 5.5 from thinking before it responds.
- `ListModels` follows every page for OpenAI, Alibaba, and Gemini. Gemini's
  `CacheListRaw` escapes page tokens, continues past empty pages, and reports
  cancellation instead of returning a partial list.
- huggingface adds `ProviderOptionMaxModels`. `ListModels` still returns the
  1000 most trending models by default, and follows more pages up to the limit.
- anthropic and baseten keep discovered model capabilities per client, so one
  client's `ListModels` no longer changes the requests of another client.
  `ChatRequest.Init` now knows only the models embedded in the release. For a
  newer model, use `GenSync` or `GenStream`, or set the fields yourself.
- anthropic requests 32000 output tokens for a model it knows nothing about,
  instead of an invalid limit of 0.
