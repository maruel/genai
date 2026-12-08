# Pending genai release notes

- alibaba: `GenOption.SearchStrategy` selects the web search strategy
  (`agent` or `agent_max`) and enables web search, sent as
  `search_options.search_strategy`. The Chat Completions endpoint returns no
  sources or citations for these searches.
- openairesponses: `GenOptionWeb.Fetch` returns `*base.ErrNotSupported`
  with `GenOptionWeb.Fetch` in `Options`, like other unsupported options,
  instead of a plain error.
- anthropic: `Tool` gains `MCPServerName`, `DefaultConfig` and `Configs` for
  `mcp_toolset` tools of MCP connector `mcp-client-2025-11-20`, with the new
  `MCPToolConfig`. `MCPServer.ToolConfiguration` and `ToolConfiguration` are
  deprecated; to upgrade, send the `mcp-client-2025-11-20` beta header and add
  a `Tool{Type: anthropic.ToolMCPToolset, MCPServerName: name}` per MCP
  server.
- Breaking: anthropic `Type` fields that hold several values use typed
  enums with the values of anthropic-sdk-go v2.19.0: `Tool.Type` is
  `ToolType`, `Caller.Type` is `ToolCaller`, `CacheMissReason.Type` is
  `CacheMissReasonType`, `BatchQueryResponse.Result.Type` is
  `BatchResultType`, error types are `ErrorType`, and `cache_control` types
  are `CacheControlType`. Untyped string constants still compile; convert
  `string` variables, for example `anthropic.ToolType(s)`.
- deepseek: tool messages no longer send `name` from `Message.User`; the API
  reference documents `name` on system, user and assistant messages only.
- groq, openrouter, pollinations, togetherai: DTOs gain message and content
  fields their APIs accept, including on tool messages: groq `document`
  parts; openrouter `input_audio`, `video_url` and `file` parts with
  `cache_control` and `prompt_cache_breakpoint`; pollinations `name`,
  `cache_control`, `video_url` parts, image `detail` and `mime_type`, and
  file `file_id` and `mime_type`; togetherai `name`.
- llamacpp, openairesponses, togetherai: tool results carry
  the tool name, which their APIs accept on tool messages and llama.cpp chat
  templates render.
- Breaking: deepseek `Message.Content` is `Contents`, a list of `Content`
  parts (`text`, `image_url`, `file`) that the user and tool messages
  accept; a single text part is sent as a string. User messages accept
  image documents, inline or by URL; deepseek-flash reads them.
- gemini: tool results that are not valid UTF-8 are sent as valid JSON;
  invalid bytes become U+FFFD instead of Go `\x` escapes, which are not
  JSON.
- anthropic: replies that hold remote MCP tool calls and results can be sent
  back in a later request. `mcp_tool_result` replies failed with
  `field Opaque.mcp_tool_result.content not found`, or `is_error not found`
  when streamed, and `mcp_tool_use` replies lost `server_name`.
  `StreamContentBlock` gains `IsError`.
- HTTP requests rejected by a redirect policy preserve the request error and
  avoid closing the response body a second time.
- Breaking out of a streamed reply closes the response body in the shared
  provider path and llama.cpp native completions. The finish function returns
  promptly. Final usage or errors in unread events may be unavailable.
- Breaking: `llamacppsrv.DownloadVersion`, `llamacppsrv.DownloadTTSVersion`,
  `llamacppsrv.DownloadRelease` and `ollamasrv.DownloadRelease` take an
  `*http.Client` after the context. Pass `http.DefaultClient` to keep the
  previous behavior.
- Breaking: genai no longer uses encoding/json v1 semantics.
  `Message.Decode`, `ToolCall.Validate`, `ToolCall.Call` and stored-message
  decoding match field names exactly instead of case-insensitively, reject
  duplicate names and invalid UTF-8, and decode numbers in `any` values as
  `float64` instead of `json.Number`; a `time.Duration` field needs its own
  JSON type. Provider DTO `any` values also hold `float64`. DTO fields typed
  `json.Number` are now concrete: groq `Seed` and huggingface `TokenID` and
  `TextOffset` are `int64`, huggingface `EstimatedCost` and cohere
  `SamplingDefaults` are `float64`, togetherai `TokenIDs` is `[]*float64`,
  baseten `StopReason` and the mistral and pollinations error `Code` are
  `string`, and the baseten error `Code` is `baseten.ErrorCode`.
  `pollinations.CodeValue` is removed.
- Breaking: logprob `Bytes` fields in the baseten, cerebras, deepseek,
  huggingface, llamacpp, ollama, openaichat, openairesponses and togetherai DTOs
  are `[]base.Uint8` instead of `[]byte`, and `ollama.Metrics` durations are
  `base.DurationNS` instead of `time.Duration`; call `AsDuration()` to convert.
  Provider decoding no longer uses the encoding/json v1 byte and duration
  options.
- `httprecord`, `subprocessrecord`, `websocketrecord`, `llamacppsrv` and
  `cmd/llama-serve` create directories with mode `0o750` instead of `0o755`.
  `smoke.EncodePCM16WAV` rejects a sample rate or data size that does not fit
  the 32-bit WAV header.
- Streaming responses now decode complete SSE events, including multiline
  payloads. At clean EOF, the final event must end with a blank line to be
  delivered. The reader ignores unknown SSE fields. llama.cpp native
  completion streams return typed provider errors
  when an error envelope arrives in the stream.
- Anthropic's stream finish functions now return the typed `*anthropic.ErrorResponse`
  for server-sent error events, preserving the error type and message.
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
- Gemini `GenSync` and `GenStream` continue a reply that stopped at the
  server's per-request decode limit (`CONTINUATION`) until the model finishes,
  as go-genai does. Replies and logprobs are concatenated and usage is summed;
  each request re-bills the input tokens. `GenStream` also resumes a dropped
  stream from its latest checkpoint token; a stream that closes without a
  finish reason after a checkpoint counts as dropped, with
  `io.ErrUnexpectedEOF`. A call sends at most 5 requests, reconnects included:
  a reply still stopped at the limit after the fifth returns the merged result
  with `genai.Pending`, and a stream that drops on the fifth fails as a failed
  continuation. A failed continuation returns the partial result with
  `*gemini.ContinuationInterruptedError`, which carries the token. Set
  `gemini.GenOption.DisableContinuation` to send one request and get
  `genai.Pending`.
- Gemini `GenSync` and `GenStream` fail a blocked prompt with an error naming
  `promptFeedback.blockReason` and its message, e.g.
  `prompt blocked: SAFETY: ...`. `GenStream` previously returned no error and
  an empty finish reason; `GenSync` reported an unexpected candidate count. A
  blocked continuation request still ends the run, now with
  `*gemini.ContinuationInterruptedError`. `ProcessStream` also fails on a
  blocked chunk.
- Gemini `PokeResult` returns an error for a failed operation
  (`Operation.Error`) instead of `genai.FinishedStop` without replies.
- `gemini.Duration` keeps fractional seconds, e.g. `"1.5s"` instead of `"2s"`,
  in `CachedContent.TTL` and `VideoMetadata` offsets. Whole seconds encode as
  before.
- Gemini adds the request and response DTOs `CreateFileRequest`,
  `CreateFileRequestFile`, `UploadFileResponse`,
  `CreateFileSearchStoreRequest`, `UploadToFileSearchStoreRequest`,
  `ImportFileRequest` and `ListCachedContentsResponse`, sourced from go-genai
  v1.80.0. Request bodies are unchanged.
- Gemini `InteractionStreamRaw` ends without error when the interaction stops
  at the server's per-request decode limit (`requires_continuation`); the final
  `interaction.completed` event carries the continuation token. A
  `requires_continuation` status update no longer fails the stream.
  `InteractionRequest` accepts no input when it sets both
  `PreviousInteractionID` and `ContinuationToken`, so a stored interaction can
  be resumed; with `Store` false, resend the original input with the token.
  Both Raw methods still send one request.
- Gemini adds `Client.Interaction` and `Client.InteractionStream`, which
  continue an Interactions request past `requires_continuation` as go-genai
  does. A stored interaction resumes from the previous response's ID without
  input; with `Store` false, the input is resent. `Interaction` merges the
  responses: steps are concatenated, usage is summed and the new
  `InteractionResponse.ContinuationIDs` lists every interaction ID.
  `InteractionStream` yields every request's events and resumes a dropped
  stream from its latest checkpoint token. A call sends at most 5 requests,
  reconnects included: a reply still stopped at the limit after the fifth ends
  with status `requires_continuation` and its token, and a stream that drops
  on the fifth fails as a failed continuation. Each request re-bills the input
  tokens. A failed continuation returns `*gemini.InteractionInterruptedError`,
  which carries the token, the interaction ID to resume from and the
  continuation IDs; the partial interaction stays in `Interaction`'s output.
  Set `gemini.GenOption.DisableContinuation` to send one request.
- Gemini's generateContent and Interactions DTOs follow go-genai v1.80.0.
  `FinishReason.ToFinishReason` maps every upstream value without panicking:
  `CONTINUATION` returns `genai.Pending`; `RECITATION`, `LANGUAGE` and the
  other filter reasons return `genai.FinishedContentFilter`; `OTHER`,
  `MALFORMED_FUNCTION_CALL` and the other aborted generations return their
  lowercased native value.
- Gemini breaking DTO changes. Typed string fields accept untyped constants
  unchanged; convert string variables with the type, e.g. `ServiceTier(v)`:
  - `SafetySetting.Category` and `Threshold` are `HarmCategory` and
    `HarmBlockThreshold`, also in `LiveSetup`. Replace a numeric threshold with
    its constant, e.g. `2` with `HarmBlockThresholdBlockMediumAndAbove`.
  - `ResponseCandidate.SafetyRatings` holds `SafetyRating`, whose `Category`
    and `Probability` are `HarmCategory` and `HarmProbability`.
  - `ResponseCandidate.GroundingAttributions` holds `GroundingAttribution`:
    rename `Countent` to `Content`; `SourceID` is an `AttributionSourceID`
    struct instead of a string.
  - `ChatResponse.PromptFeedback` is a `PromptFeedback` instead of
    `base.Unknown`. `UsageMetadata.ServiceTier` is a `ServiceTier`.
  - `ChatStreamChunkResponse` has the shape of `ChatResponse`; its candidates
    are `ResponseCandidate`.
  - `Tool.GoogleSearchRetrieval.DynamicRetrievalConfig.Mode` is a
    `DynamicRetrievalConfigMode`; `DynamicThreshold` is a `*float64` because 0
    is valid.
  - Anonymous structs are named: `GenerationConfig`, `SpeechConfig`,
    `FunctionCallingConfig`, `GoogleSearchRetrieval`, `DynamicRetrievalConfig`,
    `CitationMetadata` and `CitationSource`. Code that spelled the anonymous
    type in a composite literal must use the name.
  - Live and generateContent share one type per go-genai type. Rename
    `LiveSpeechConfig` to `SpeechConfig`, `LiveVoiceConfig` to `VoiceConfig`,
    `LivePrebuiltVoiceConfig` to `PrebuiltVoiceConfig`,
    `LiveReplicatedVoiceConfig` to `ReplicatedVoiceConfig`,
    `LiveMultiSpeakerVoiceConfig` to `MultiSpeakerVoiceConfig`,
    `LiveSpeakerVoiceConfig` to `SpeakerVoiceConfig`,
    `LiveVoiceConsentSignature` to `VoiceConsentSignature`, `LiveServiceTier`
    to `ServiceTier` and `LiveTrafficType` to `TrafficType`, including their
    constants (e.g. `LiveServiceTierStandard` to `ServiceTierStandard`).
- Gemini's predict, long-running operation, error and Live DTOs follow
  go-genai v1.80.0. `Operation` decodes the `error.details` array that the
  server sends, and `Video` reads `encodedVideo` and `encoding`, the Gemini API
  names of the video bytes and MIME type. `MediaResolution` constants send the
  `MEDIA_RESOLUTION_*` names the API accepts. Breaking changes:
  - Anonymous structs are named: `Image` (`ImageInstance.Image`),
    `GeneratedImage` and `SafetyAttributes` (`ImageResponse.Predictions`),
    `OperationResponse`, `GenerateVideoResponse`, `GeneratedVideo` and `Video`
    (`Operation.Response`), and `ErrorDetail`, `FieldViolation`,
    `ErrorViolation` and `HelpLink` (`ErrorResponseError.Details`). Code that
    spelled the anonymous type in a composite literal must use the name.
  - `ErrorDetail.Metadata` and `ErrorViolation.QuotaDimensions` are
    `map[string]string`: replace `Metadata.Service` with
    `Metadata["service"]`, and `QuotaDimensions.Model` with
    `QuotaDimensions["model"]`.
  - `Status.Details` is a `[]ErrorDetail` instead of a map.
  - Live and generateContent share one type per go-genai type. Replace
    `LiveError` with `ErrorResponseError`, whose `Code` is an `int64`;
    `LiveTranscriptionConfig` with `AudioTranscriptionConfig`, whose
    `Diarization` and `WordTimestamp` are `*bool`; `LiveTranscriptionMode` with
    `AudioTranscriptionMode`, including its constants (e.g.
    `LiveTranscriptionModeSmart` to `AudioTranscriptionModeSmart`); and
    `LiveModalityTokenCount` with `ModalityTokenCount`.
  - `ModalityTokenCount.Modality` is a `MediaModality`, which adds `DOCUMENT`
    and `VIDEO`: compare it with `MediaModalityText` instead of `ModalityText`.
  - `ModalityUnspecified` is `MODALITY_UNSPECIFIED` and
    `MediaResolutionUnspecified` is `MEDIA_RESOLUTION_UNSPECIFIED` instead of
    the empty string; leave the field empty to omit it.
  - `VideoMetadata.FPS` is a `float64`, so it accepts fractional rates.
  - `RAIMediaFilteredCount` and `RAIMediaFilteredReasons` moved from each
    generated sample to `GenerateVideoResponse`, where the server sends them:
    read `Operation.Response.GenerateVideoResponse.RAIMediaFilteredCount`
    instead of `GeneratedSamples[i].RAIMediaFilteredCount`.
- Gemini Live setups add `LiveGenerationConfig.Seed` and
  `EnableAffectiveDialog`, `LiveProactivityConfig.ProactiveVideo`, and
  `AudioTranscriptionConfig.SourceText`. Function response parts add
  `MediaProcessing`, `MediaResolution`, `VideoMetadata`, `DocumentMetadata`,
  `SpreadsheetMetadata` and `AudioMetadata`; blobs and file data add
  `DisplayName`. `VideoMetadata` adds `ContentLayers`, a list of
  `VideoContentLayer`, for function response and generateContent parts.
  `ThinkingLevelXHigh`, `ModalityVideo`,
  `LiveFunctionBehaviorUnspecified` and
  `LiveTurnCompleteImageProhibitedInput` are added. `ImageResponse` decodes
  `raiFilteredReason` and the enhanced `prompt`; `ErrorDetail` decodes every
  google.rpc error detail type.
- `gemini.ChatRequest` adds `ServiceTier`, `ContinuationToken`, `Labels` and
  `Store`; `GenerationConfig` adds `ResponseJSONSchema`, `ImageConfig` and
  `AudioTranscriptionConfig`; `ToolConfig` adds `RetrievalConfig` and
  `IncludeServerSideToolInvocations`. Responses decode `ModelStatus` and
  `UsageMetadata.TrafficType`. `InteractionRequest` adds `ContinuationToken`.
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
- OpenAI (`openaibase`, `openaichat`, `openairesponses`) removes dead Sora
  video model selection (`openaibase.Client.SelectBestVideoModel` and
  `openaibase.Client.IsVideo`) and `ModalityVideo` routing following the Sora
  API shutdown, and moves shared `/v1/batches` HTTP operations (`BatchCreate`,
  `BatchGet`, `BatchCancel`, `BatchList`, and `BatchListResponse`) into
  `openaibase`.
- `openairesponses.Client` adds `CompactRaw` (`POST /v1/responses/compact`),
  `InputTokensCountRaw` (`POST /v1/responses/input_tokens`),
  `InputItemsListRaw` (`GET /v1/responses/{id}/input_items`), `DeleteRaw`
  (`DELETE /v1/responses/{id}`), `CancelRaw`
  (`POST /v1/responses/{id}/cancel`), and `PokeStreamRaw`
  (`GET /v1/responses/{id}?stream=true&starting_after=...`).
- `openairesponses` replaces flat colliding wire fields with typed unions:
  `Response.ToolChoice` (`ToolChoice`), `Response.Instructions` (`Instructions`),
  `Response.Conversation` (`Conversation`), `Tool.Filters` (`ToolFilters`),
  `Tool.Environment` (`ToolEnvironment`), `Tool.Container`
  (`CodeInterpreterContainer`), `Message.Output` (`ToolOutput`),
  `Message.Arguments` (`ToolArguments`), `Message.Action` (`MessageAction`,
  replacing `WebSearchAction`), `Message.Error` (`MessageError`), and
  `Message.Tools` (`MessageTools`). `Tool.Type` uses typed `ToolType` enums,
  `Message` models additional Responses tool/output items (`shell_call`,
  `apply_patch_call`, `custom_tool_call`, `code_interpreter_call`,
  `image_generation_call`, `mcp_call`, `tool_search_call`, `program`,
  `compaction_trigger`, `configuration_update`), and `Message.To` /
  `ProcessStream` surface `file_search_call` citations and completed
  `image_generation_call` images as `genai.Reply.Doc`.
- `openaibase` Realtime updates: `TurnDetection.CreateResponse` and
  `TurnDetection.InterruptResponse` change from `bool` to `*bool` with
  `omitzero`; `RealtimeOption` adds `NoiseReduction`, `TurnDetection`
  (`server_vad` tuning and `semantic_vad`), `AudioOutputSpeed`, `VoiceID`,
  `InputTranscriptionPrompt`, `InputTranscriptionLanguages`,
  `InputTranscriptionKeywords`, `InputTranscriptionDelay`, `IncludeLogprobs`,
  `Tracing`, `ParallelToolCalls`, and `ImageDetail`; realtime transcription
  sessions now support server-VAD multi-utterance streaming; and `Session` /
  transcription sessions surface `InputTranscriptDelta`,
  `InputTranscriptCompleted`, `InputTranscriptSegment`, `DTMFEvent`,
  `InputAudioTimeout`, and `OutputAudioBufferEvent` provider events.
- `openaibase` Realtime MCP & client secrets: `RealtimeOption.MCPTools`
  declares MCP tools alongside portable function tools; `Session` accepts
  `ToolMCP` in setup acknowledgements, surfaces `MCPListToolsEvent`,
  `MCPCallEvent`, and `MCPApprovalRequestEvent` provider events, and adds
  `Session.SendMCPApprovalResponse`; and `openaibase.Client`,
  `openaichat.Client`, and `openairesponses.Client` add
  `RealtimeClientSecretCreate` (`POST /v1/realtime/client_secrets`, rejecting
  `AuthCodex` with `base.ErrNotSupported`).
- OpenAI (`openaibase`, `openaichat`, `openairesponses`) image support adds
  multipart image edits (`POST /v1/images/edits` for up to 16 inline input
  image `Doc`s via `GenDoc` and `GenDocStream`), native SSE image streaming
  (`openaibase.Client.GenDocStream`, now the default for `GenStream` on GPT
  image models except `gif`/`svg` output formats, falling back to simulated
  streaming for `dall-e-*` and non-streaming formats), and expanded
  `GenOptionImage` controls (`Quality`, `OutputFormat`, `OutputCompression`,
  `Moderation`, `Complexity`, `SafetyIdentifier`, and `PartialImages`) with
  typed enums (`ImageQuality`, `ImageOutputFormat`, `ImageModeration`,
  `ImageStreamEventType`).
- `openairesponses.WebSocketConn` adds `stream_id` multiplexed lanes via
  `Lane` (`WebSocketLane`, implementing `genai.Provider` and `io.Closer`),
  mid-flight steering (`Steer`, `SteerRaw`, `WSSteerRequest`, `SteerInput`,
  `SteerEvent`, `SteerRequiredInput`, `SteerErrorCode`, `SteerPendingReason`,
  and automatic continuation across `incomplete_details.reason == "steered"`
  into the successor response), `RecvRaw`, and bounded connection recovery
  (`Reconnect`, `Recover`, `WebSocketRecoveryOptions`). `Client.WebSocket`
  no longer sends the legacy `OpenAI-Beta: responses=v1` header.
- `openaibase.Client`, `openaichat.Client`, and `openairesponses.Client`
  generalize `FileAdd` to accept `*FileAddOptions` (configurable `FilePurpose`
  and `FileExpiresAfter`, defaulting to `batch` when `nil`) and return `*File`,
  replace `FilesListRaw` with `FilesList` (cursor pagination and filtering via
  `FilesListOptions`), and expose `FileGetMeta` (`GET /v1/files/{id}`).
  `openaibase.Client` also adds chunked `/v1/uploads` (`UploadCreate`,
  `UploadPartAdd`, `UploadComplete`, `UploadCancel`). `openairesponses.Client`
  adds `/v1/conversations` and `/v1/conversations/{id}/items` CRUD
  (`ConversationCreateRaw`, `ConversationGetRaw`, `ConversationUpdateRaw`,
  `ConversationDeleteRaw`, `ConversationItemsCreateRaw`,
  `ConversationItemGetRaw`, `ConversationItemsListRaw`, and
  `ConversationItemDeleteRaw`, rejecting `AuthCodex` with
  `base.ErrNotSupported`).
- `openaichat` completes Chat Completions `openai-go` v4.3.0 parity:
  - Adds typed Moderation unions (`ChatModerationRequest`,
    `ChatModerationResponse`, `ModerationOutcome`, `ModerationResult`) on
    `ChatRequest`, `ChatResponse`, and `ChatStreamChunkResponse`.
  - Adds custom tools (`ToolTypeCustom`, `CustomTool`, `CustomToolFormat` with
    `text`/`lark`/`regex` grammar formats, `CustomToolCall`) with streaming
    delta accumulation in `ProcessStream`.
  - Breaking: `ChatRequest.ToolChoice` is now a typed `ToolChoice` union
    (mode strings, named function/custom tools, and `allowed_tools`),
    `ChatRequest.Audio.Voice` is now a typed `AudioVoice` union (built-in voice
    name or `{"id": "voice_..."}`), and `Tool.Type`/`ToolCall.Type` use typed
    `ToolType`. `GenOptionAudio` adds `VoiceID` (mutually exclusive with
    `Voice`).
  - `GenOptionText` adds `Store *bool` to opt out of server-side storage while
    preserving `Init`'s `store: true` default.
  - `openaichat.Client` adds Stored Chat Completions CRUD and Messages
    endpoints: `CompletionGetRaw`, `CompletionUpdateRaw`,
    `CompletionDeleteRaw`, `CompletionsListRaw`, and
    `CompletionMessagesListRaw` (`StoreMessage` with `content_parts`).
