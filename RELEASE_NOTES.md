# Pending genai release notes

- `llama-serve` now downloads llama.cpp v1.2.0 by default. Use
  `-version v1.1.1` to keep using the previous release.
- llamacpp `SystemOne` supports NVIDIA Nemotron 3.5 Decision, which requires
  llama.cpp v1.2.0. `SystemOneRequest.Validate` no longer requires question
  instructions or 2 to 10 score levels, because these limits depend on the
  model. The server rejects a request that the loaded model does not support.
- gemini `SystemOne` sends the text of a JSON state document that holds a string.
  It used to send the quoted JSON literal.
- llamacpp `ListModels`, and `New` with a model tier, return an error instead of
  panicking when the server is not a llama-server, such as Ollama.
- gemini and cloudflare resolve `ModelCheap`, `ModelGood` and `ModelSOTA` to a
  decision model when combined with
  `genai.ProviderOptionModalities{genai.ModalityDecision}`. gemini selects the
  newest decision model for every tier; cloudflare selects CLEF models by price.
  `gemini-decision-2` and `clef-2` are qualified.
- cloudflare `Capabilities().SystemOne` is only true for a decision model, and
  `SystemOne` returns `base.ErrNotSupported` otherwise. To use an explicit model
  that is not named after CLEF, add
  `genai.ProviderOptionModalities{genai.ModalityDecision}`.
- `genai.DecisionUsage` gains `InputCachedTokens` and `InputCacheWriteTokens`.
  openairesponses reports both and gemini reports cached tokens;
  `adapters.ProviderUsage` accumulates them.
- openairesponses answers typed decisions with `SystemOne` through
  `POST /v1/decisions`. Create the client with
  `genai.ProviderOptionModalities{genai.ModalityDecision}`; every model tier
  then selects `gpt-6-luna`, the only supported model. `SystemOne` accepts inline
  images. When the model refuses some questions, it returns the other answers
  together with a `*openairesponses.DecisionRefusedError`. `SystemOneRaw` exposes
  the native request, including conversations and prompt caching.
- websocketrecord `Recorder.Drained` signals that a client has read every
  replayed message and that nothing more arrives until it sends.
  `smoke.RealtimeReplay` gains `Drained`: a session that implements it must
  add the method, or smoke treats the session as live.
- dsh `NewToolInput` types `subagent_fork`, named by `ToolSubagentFork`, as
  `SubagentToolInput`.
- claudecode `AgentOutput` types the Agent tool's `tool_use_result`,
  including `ResolvedModel`, the model ID that an agent ran. antigravity
  documents that `InvokeSubagentInput.Model` can hold a model display name.
- opencode `TaskToolInput` gains `Model` and `ReasoningEffort`. OpenCode
  ignores them, but models send them when asked to choose a subagent's model,
  so strict decoding of recorded task calls accepts them.
- Building now requires Go 1.27.5 or later.
- antigravity, dsh and opencode export `NewToolInput(name)`, which returns the
  typed ACP rawInput of a tool or nil. opencode types the apply_patch, edit,
  execute, glob, grep, invalid, lsp, plan_exit, question, skill, todowrite,
  webfetch, websearch and write inputs. antigravity's `ReadFileInput` gains the
  multimodal read options and `InvokeSubagentInput` gains `Fork`, `Count` and
  `WorkspaceURI`.
- codex `NewServerRequestParams(method)` returns the typed params of a
  server-to-client request: the command, file change and permissions approval
  requests, `item/tool/requestUserInput`, `mcpServer/elicitation/request`,
  `item/tool/call`, `account/chatgptAuthTokens/refresh`,
  `attestation/generate`, `currentTime/read` and the v1 `applyPatchApproval`
  and `execCommandApproval`.
- WebRTC peers: a remote client such as a browser can exchange a realtime
  session's audio with the provider directly while the server keeps the API
  key, setup, tools and context. `genai.Provider.PrepareRealtimePeer`
  returns a `genai.RealtimePeer`: `Plan(ctx)` lists the ICE servers and data
  channels the client creates, `Answer` exchanges its SDP offer for the
  provider's answer, and `Session(ctx, relay)` opens a media-less
  `genai.RealtimeSession`, whose `Info().PeerMedia` is true and whose `Send` rejects audio. The session runs
  over the provider's server control connection, or over the channels the
  plan marks `Relay`, which the client relays through the server's
  `genai.RealtimeRelay` of `genai.RealtimeRelayMessage`s. A plan may hold TURN
  credentials for one connection: pass it to the client only and never log it.
  A later `Answer` renegotiates media where the provider supports it; the
  session emits `genai.RealtimeEventPeerRenegotiate` when the provider requires
  it.
  A session with `RealtimeCapabilities.PlaybackReports` needs the client's
  receiver counters as a `genai.RealtimePlayback` every 100 ms.
  `RealtimeSessionInfo.Validate` accepts zero audio formats only with
  `PeerMedia`. Preparing and closing a peer leaves no provider session, so it
  checks that a model serves peers.
- gemini implements it for `gemini-live-duplex-1`: the first `Answer`
  creates the interaction with `POST /v1beta/interactions`, so credential and
  model errors surface there; each `Answer` posts its offer to
  `POST /v1beta/interactions/{id}:webrtc`; and the `LiveInteractionSession`
  runs over the relayed `events` channel, which Gemini also opens from its
  side. `interaction.requires_reconnection` becomes
  `genai.RealtimeEventPeerRenegotiate`. Gemini answers as an ICE-lite peer, so
  clients need no STUN or TURN server.
- openairesponses implements it for GPT-Live models: `Answer` posts the offer
  and session configuration to `POST /v1/live/sessions` with the client's data
  channel locked to no events, and `Session` attaches the
  `/v1/live/sessions/{id}/attach?graceful_close=false` sideband, which carries
  tool calls, appends, usage and `session.close`. GPT-Live cannot renegotiate
  media; a second `Answer` returns `base.ErrNotSupported`. WebRTC sessions
  reject PCM formats in `genai.RealtimeOptionAudio`. Sideband sessions report
  `session.paused` and `session.resumed`, which the WebSocket session also
  passes through now, as provider events.
- openaichat and openairesponses implement it for `gpt-realtime` models as
  `openaibase.RealtimePeer`: `Answer` posts the offer and session configuration
  to `POST /v1/realtime/calls`, `Session` attaches the `call_id` sideband, and
  closing it hangs up the call. The plan has no data channel, and `Answer`
  rejects an offer that negotiates one, because OpenAI cannot restrict what a
  client sends on it. Media cannot renegotiate; a second `Answer` returns
  `base.ErrNotSupported`. WebRTC sessions also reject PCM formats,
  `genai.RealtimeTurnManual`, `genai.RealtimeTruncate` and transcription
  sessions. `genai.RealtimeCancel` also drops the reply's audio that OpenAI
  still buffers for the client, and accepts the ID of a response that finished
  generating but still plays. The session emits one
  `genai.RealtimeEventInterrupted` for each response that lost audio, queued
  ones included, which may follow that response's `TurnDone`.
- alibaba implements it for `qwen-audio-3.1-live` in Singapore and Beijing:
  `Answer` opens the control WebSocket and sends the offer with the whole
  configuration, `Session` returns an `alibaba.LiveSession` over it, and every
  failure closes it, since Alibaba bills from the offer until then. Instructions
  and tools are fixed by the offer, `genai.RealtimeCancel` is not supported, and
  media cannot renegotiate. Text without `Generate` is best effort: Alibaba has
  no passive context, so the session's instructions tell the model not to answer
  it. The model may ignore user text, without an error. A client can answer a
  pending function call on its data channel, and the server's own result then
  fails with a `genai.RealtimeEventError`.
- moss implements it for `moss-live-1.1`: `Plan` requests a grant with TURN
  servers, since MOSS accepts relay candidates only, `Answer` posts the offer,
  and the `moss.RealtimeSession` runs over three relayed data channels. It
  answers MOSS's playback protocol from the `genai.RealtimePlayback` reports, so
  clients need no MOSS code; without reports, MOSS interrupts the reply after
  about 15 s. MOSS counts speech that the client received and muted as heard. A
  session ends after 60 minutes, MOSS's limit for one connection; media cannot
  renegotiate, and a second `Plan` or `Answer` returns `base.ErrNotSupported`.
  `moss.RTCError` is a refused request; it names the account's limit of
  concurrent connections.
- `Close` of a gemini Live Interactions or moss session waits, while a `Receive`
  runs, until it yielded the final usage: gemini up to the ping timeout, moss up
  to 5 seconds. A gemini session ended with `LiveInteractionSession.Complete`
  waits in `Close` too. Both dropped it before. `Receive` then ends with `io.EOF`,
  and a moss WebSocket session now sends `session.close`. When a client relays
  the provider's data channels, keep relaying until `Close` returns. Call
  `Close` outside the `Receive` loop, which it otherwise waits for in vain.
- A rejected realtime WebSocket handshake reports its HTTP status, e.g.
  `realtime WebSocket handshake failed: HTTP 503`.
- alibaba realtime sessions reject a function call whose ID an earlier call
  in the session used, and remember at most 4096 call IDs per session, like
  the OpenAI and llama.cpp sessions whose call tracking they now share.
- `genai.Usage.SessionSeconds` is the duration of a realtime session billed by
  time instead of tokens; `Usage.Add` sums it. An openairesponses GPT-Live
  session reports `session.usage.updated` as `genai.RealtimeEventUsage` with
  the seconds billed since the previous update, instead of a provider event.
  A usage event for the seconds billed after the last update precedes
  `session.closed`, so the usage events add up to the session total. moss
  sessions report the active voice time of `session.closed` the same way, and
  gemini Live Interactions sessions the billed time of each status update, which
  they reported as `InputAudioSeconds`. Gemini counts each connection of an
  interaction from zero, so a `LivePeer` session adds them up; it dropped the
  usage of a later connection until it exceeded the earlier one's.
  The scoreboard Usage column counts billed duration, so `gpt-live-1.2` now
  shows usage.
- Realtime errors carry the provider's error text. `genai.RealtimeError.Message`
  is the server's message when it reports one, and a fixed summary otherwise,
  in alibaba, gemini, llamacpp, moss, openaibase and the OpenAI providers. An
  OpenAI `/v1/realtime` setup rejection now returns the server's code and
  message, e.g. `realtime provider rejected setup: invalid_model: Model ... is
  not supported in realtime mode`, instead of the fixed text. Scoreboard
  `refused` reasons change accordingly.
- smoke: the realtime `tools` probe runs on models that output audio only. The
  session factory falls back from text output to audio output with output
  transcription, as for the `image` probe, and the probe reads the answer from
  the transcript. A `tools` turn that fails is recorded as a failed probe
  instead of failing the run, like `audio_tool`; a regression from a recorded
  tool pass still fails it. `RealtimeSessionFactory` implementations must
  apply the same fallback for `RealtimeProbeTools`.
- smoke: a realtime tool probe whose session the provider fails to open now
  fails instead of being skipped, unless the error is `base.ErrNotSupported` or
  a server close, like the other probe sessions. A server error rejecting a
  malformed tool setup no longer passes as an unsupported capability.
  `RunRealtimeScenario` logs every failed probe as a warning.
- dsh types the edit, write, read_image, glob, grep, skill, web_fetch,
  web_search, job_output, job_list and job_kill inputs. antigravity types the
  search_web and call_mcp_tool inputs (`SearchWebInput`, `CallMCPToolInput`).
- antigravity types the read_file, write_file and send_message inputs
  (`ReadFileInput`, `WriteFileInput`, `SendMessageInput`), edit and write
  `ArtifactMetadata`, and `RunCommandInput.NotificationTimeout`. dsh types the
  read and bash inputs (`ReadToolInput`, `BashToolInput`).
- antigravity `InvokeSubagentInput.Model`, acp
  `AgentCapabilities.MCPCapabilitiesSnake` and claudecode
  `APIErrorParams.LoginExpired` decode fields agy and Claude Code send.
- `smoke.RunRealtimeScenario` hands its probe outcomes to the provider, or a
  provider it wraps through `genai.ProviderUnwrap`, that implements the new
  `smoke.RealtimeProbeChecker`. `smoke.RealtimeProbeResult` gains JSON tags
  (`probe`, `skipped`, `failed`, `reason`). Probe failure reasons no longer
  quote the wait durations, which differ between a live run and a replay.
- `genai.RealtimeSessionInfo.Validate` checks the invariants every
  `RealtimeSession.Info` must satisfy: valid formats, distinct supported input
  kinds, an accepted turn mode, `RealtimeCapabilities.TurnEvents` for manual and
  server sessions, and no `AudioCommit` for duplex sessions. smoke qualification
  calls it instead of its own copy. Providers implementing `RealtimeSession`
  should return an `Info` that passes it.
- `smoke.WithRealtimeSessionName` names the realtime session opened with a
  context, and `smoke.RealtimeSessionName` reads the name back. smoke names
  each session after the probe that opens it (`setup`, `image`, `tools`,
  `transcription`, ...) and the support check `supported`, so a recording
  provider can name fixtures after sessions. A wrapper that records realtime
  sessions should read the name instead of counting connections: a new probe
  then no longer shifts every later fixture.
- `websocketrecord.Recorder.Close` fails a replay that deviates from its
  fixture. The error names the fixture line and quotes the expected and
  received payloads around the first differing byte. A deviation is a client
  message that differs from its line, a client message after the last line,
  or a client that stops, or never connects, before it sends every client
  line; server lines left unread do not count. A replayed connection no
  longer closes at the end of the fixture: it stays open until the client
  closes it. In replay mode `Discard` now reports the same errors. Tests that
  ignored `Close` errors in replay should check them.
- `websocketrecord` records a server that drops the connection without a
  close frame as a final close line with status 1006 (abnormal closure), and
  replay drops the client's connection at that line. Such a replay used to
  wait for a client message that never came.
- In record mode, `websocketrecord.Recorder.Close` waits up to 2 seconds for
  open connections to end before it cancels them, so a client's final message
  reaches the fixture. `Discard` still cancels them at once.
- openairesponses `ConnectRealtime` opens `gpt-live-*`
  conversation models, such as `gpt-live-1.2`, over OpenAI's full-duplex
  `/v1/live/sessions` WebSocket instead of `/v1/realtime`, which rejects them;
  `gpt-live-transcribe` keeps its `/v1/realtime` transcription path. The
  session is an `*openairesponses.LiveSession` reporting `genai.RealtimeTurnDuplex` without
  `RealtimeCapabilities.TurnEvents`. Text with
  Generate prompts the model through `session.instructions.append`; text
  without Generate adds silent context through `session.thinking.append`.
  Each command takes at most 500 tokens, so longer text is split into
  consecutive commands of at most 500 bytes; with Generate, only the last
  prompts. The model reads appended context at about 170 to 240 tokens per
  second of streamed audio: 13 KB of context delayed a reply by 17 to 22
  seconds.
  `genai.RealtimeOptionTools` enables OpenAI's Responses delegation: a backend
  Responses model, `gpt-6-luna` unless `openaibase.RealtimeOption.LiveDelegationModel`
  names another, runs the function tools and is billed separately. GPT-Live
  does not see the backend tools, so the session appends a "Backend tools"
  section listing each tool's name and description to the instructions. Calls
  arrive as one `RealtimeEventContentToolCalls` batch per backend response and
  are never cancelled. Effort levels, commits, documents, cancellation,
  truncation, session updates and `RealtimeOption.MCPTools` return
  `base.ErrNotSupported`. The model's timeline advances only as input audio
  arrives, so the session streams 100 ms of silence, tagged
  `event_id: "keepalive"` (`openairesponses.LiveKeepaliveEventID`), whenever
  the caller sends no audio for 150 ms; a caller may send speech only. Output
  audio streams continuously, silence included. `Close` sends `session.close`,
  which ends the session and its billing, and while a `Receive` runs waits up
  to the ping timeout for it to read `session.closed`, so the final usage
  reaches the caller. Call `Close` before cancelling the `Receive` context: cancelling it
  closes the connection, and `Close` then sends nothing.
- `genai.RealtimeTurnDuplex` is a new `RealtimeSessionInfo.TurnDetection`
  value for full-duplex models: the model listens and speaks at the same time
  and decides when to speak. Such a session takes audio at playback speed,
  silence included, without Commit. Sessions report the mode but callers
  cannot request it: `RealtimeTurnDetection` and `RealtimeUpdate` validation
  reject it. Code that switches on `TurnDetection` should handle the new
  value. smoke streams 5 seconds of silence after each prompt to a duplex
  session and counts only its text and output transcripts as output, since
  its output audio streams silence.
- Breaking: `genai.RealtimeCapabilities.TurnEvents` reports that a session
  ends each turn with `RealtimeEventTurnDone`, preceded by
  `RealtimeEventGenerationDone` for each response. The turn mode now states
  only who decides when to speak. Every manual and server session reports
  `TurnEvents`; a duplex session reports it when its provider marks turn ends.
  Upgrade: a caller that inferred turn ends for every `RealtimeTurnDuplex`
  session should test `Info().Capabilities.TurnEvents` instead, and a custom
  `genai.RealtimeSession` with manual or server turns must set it, or smoke
  rejects the session. smoke ends a turn of a session without `TurnEvents` 3
  seconds after its last text or output transcript. Its tool probes bound the
  waits for the call and the answer instead of awaiting `TurnDone`, and
  report neither `AsyncToolTurnEnded` nor `AsyncToolTurnHeld`.
- The provider scoreboard summary displays Text and Tool symbols in legend
  order regardless of model result order. It also combines JSON capabilities
  across models and displays the array marker once.
- Refreshed the hosted provider model catalogs and scoreboards. Preferred
  model IDs can change with the live catalog. Use an explicit model ID when
  an application depends on a specific model.
- Cerebras now selects `inkling-2-small` for both `genai.ModelGood` and
  `genai.ModelCheap`.
- Gemini text model selection now prefers `gemini-4-carbon` for
  `genai.ModelSOTA`, `gemini-4-neon` for `genai.ModelGood`, and
  `gemini-4-helium` for `genai.ModelCheap`. Use an explicit model ID
  to keep the previous selection.
- The Gemini scoreboard now covers `gemini-live-1` through
  `ConnectRealtime`.
- Gemini `ConnectRealtime` supports the full-duplex `gemini-live-duplex-1`
  through Google's Live Interactions WebSocket API and returns a
  `*gemini.LiveInteractionSession`. It accepts 16 kHz speech and images; send
  an image `Doc` alone, as one video frame, and stream video as successive
  frames. Text and non-image documents are rejected. It reports
  `genai.RealtimeTurnDuplex` with `RealtimeCapabilities.TurnEvents`: the
  interaction status marks turn ends, so it emits `RealtimeEventTurnDone`, and
  a requested turn mode is rejected. It streams silence while
  the caller sends no audio, because the model paces its output on continuous
  input. It accepts `genai.IncludeReasoning` and reports no reasoning. Tool
  calls are non-blocking, and `Close` ends the interaction.
  With `gemini.RealtimeOption.SessionResumption`, the session emits a
  `*gemini.Resumption` whose handle is the interaction ID and `Close` only
  detaches; reconnect with `ResumeHandle` and `ResumeToolCalls`, as with
  BidiGenerateContent, and call `LiveInteractionSession.Complete` to end the
  interaction.
- smoke qualifies realtime sessions that accept no text input with audio
  turns, and asks the image question aloud after sending the image alone. A
  realtime scenario now declares text input only when the text probe passed.
- `internal/cmd/gen-realtimespeech` takes the phrase names to write. Its
  output is not byte-reproducible, so name only the phrases to change.
- `websocketrecord.Recorder.Skip` leaves timing-driven client keepalives out of
  a fixture and ignores them during replay.
- Cloudflare excludes models outside its text generation task when selecting
  a text model. OpenAI can select a Flare image model for `genai.ModelCheap`
  when its catalog no longer lists a Mini image model.
- Updated the provider wire types for current catalog and inference responses
  from Baseten, Hugging Face, Mistral, OpenAI, OpenRouter, and Pollinations.
  Alibaba streaming also handles responses that send reasoning and answer
  text in one chunk.
- `scoreboard.RealtimeFunctionality.InputTranscript` records whether a
  realtime conversation sent transcripts of the user's speech: `unrequested`
  when they arrived without `RealtimeOptionAudio.InputTranscription`,
  `requested` when they arrived only with it, and empty when they never did.
  `InputTranscriptUsage` records that the transcripts carried usage of their
  own, as a separately billed transcription model reports. smoke measures both
  with a new `input_transcript` probe that requests transcription only when
  the earlier sessions showed none.
- A final `RealtimeEventTranscriptInput` carries the transcription model's
  usage in `RealtimeEvent.Usage` when the provider reports it: openaichat,
  openairesponses and their transcription sessions map OpenAI's
  `TranscriptionUsage` there. `genai.Usage.InputAudioSeconds` holds the audio
  duration that a duration-billed transcription model reports.
- `scoreboard.RealtimeFunctionality.AsyncTools` records that a realtime
  conversation honored `genai.RealtimeTool.Async`: the tool call's turn ended
  before the result, and the late result started the answer. The smoke tool
  probes now declare their tool async and wait up to 15 seconds after the call
  for the turn to end before they send the result; `smoke.RealtimeReport`
  reports `AsyncToolTurnEnded` or `AsyncToolTurnHeld`.
- `RealtimeOptionAudio.OutputFormat` requests the sample rate of generated
  audio; `RealtimeSessionInfo.OutputFormat` reports the rate in use. moss maps
  it to `media.configure` and accepts 16000, 24000 and 48000 Hz. alibaba,
  gemini and openaichat accept only their native 24000 Hz, llamacpp rejects any
  request because the server picks the model's rate, and transcription
  sessions reject it. A rejected rate returns `base.ErrNotSupported` before
  connecting.
- Breaking: `moss.RealtimeOption.OutputSampleRate` is removed; set
  `genai.RealtimeOptionAudio.OutputFormat.SampleRate` instead.
- `scoreboard.RealtimeFunctionality.OutputSampleRates` lists the other output
  rates a conversation spoke at, beside the native `OutputSampleRate`. smoke
  measures it with one `output_rate_<Hz>` probe per rate in
  `smoke.RealtimeOutputRates` except the native one; a rate refused before
  connecting opens no session. The scoreboard table shows them in parentheses
  after the native rates, such as `16k/24k (16k, 48k)`.
- `scoreboard.Score.VoiceCatalog` counts the prebuilt voices that the
  provider's voice-listing API returns; gemini's `ListVoices` returned 2150 on
  2026-12-17. `scoreboard.RealtimeFunctionality.CatalogVoices` records per
  model that a session spoke with a catalog voice outside `Voices`, which keeps
  the short list of voices the provider documents for realtime sessions. smoke
  measures it with a `catalog_voice` probe: `RunRealtimeScenario` takes the
  voice as a new argument, and `smoketest.RunOptions.RealtimeCatalogVoice`
  supplies it per model. The scoreboard table shows the catalog size in the
  Voices cell of models whose catalog voice spoke.
- gemini `ListVoicesRequest.LanguageCode` filters the catalog on the Gemini
  API endpoint, unlike the Cloud Text-to-Speech list method.
- websocketrecord records the server's close status and reason as a final
  `{"dir":"<","type":"close",...}` fixture line and replays them, so a
  recorded refusal by close, such as Gemini Live's 1008 for a model without
  bidiGenerateContent, replays as the same close instead of a normal one.
  Fixtures without the line replay as before; older releases reject fixtures
  that contain it.
- Breaking: gemini Live sessions enable sliding-window context compression by
  default, so they outlive the context window by dropping the oldest turns, as
  OpenAI Realtime's default truncation does, and audio sessions no longer end
  after 15 minutes. `gemini.RealtimeOption.Compression` is a value: set
  `Compression.Disabled` to keep the previous behavior, and drop
  `&gemini.RealtimeCompression{}`, now the default.
- A client for a model whose realtime sessions the scoreboard measured
  speaking reports those sessions' outputs from `OutputModalities` when
  `ProviderOptionModalities` is unset: audio for gemini live models, and audio
  and text for alibaba `qwen-audio-3.1-realtime-flash`, llamacpp LFM3 Audio and
  Omni, and openaichat and openairesponses `gpt-realtime-2.1`. They reported
  text. Chat still returns text when text is among the output modalities; with
  audio alone, alibaba, gemini, llamacpp and openaichat chat calls return
  `base.ErrNotSupported` before sending a request, and openairesponses keeps its
  audio output error. Use `ConnectRealtime` for speech.
- Breaking: `ProviderOptionModalities` for such a model accepts exactly the
  subsets of those outputs. alibaba, llamacpp, openaichat and openairesponses
  now accept audio, and audio with text; llamacpp rejects decision and
  embedding for these models, and gemini rejects text for its live models.
- `scoreboard.Score.ChatOutputs` and `RealtimeOutputs` return the output
  modalities the scoreboard measured for a model.
- Breaking: codex `RateLimitSnapshot.SpendControlReached` and
  `GetAccountRateLimitsResponse.OrdinaryUsageAllowed` are `*bool`; nil means
  Codex did not report the value. Compare with `nil` before dereferencing.
- codex types `config/read` (`RequestConfigRead`, `ConfigReadParams`,
  `ConfigReadResponse`, `Config`) and `account/rateLimits/read` params
  (`RequestAccountRateLimitsRead`, `GetAccountRateLimitsParams`).
- pi `NewResponseData` returns the data DTO of a successful response by
  command, including the new `PromptData` and `QueuedInputData` dispositions.
  `ReadToolArgs` and `BashToolArgs` type the read and bash tool arguments.
- claudecode `SkillInput` and `AgentInput` type the Skill and Agent tool
  inputs.
- Breaking: claudecode `NewOutputMsg("control_response")` returns
  `*OutputControlResponseMsg` instead of `*InputControlResponseMsg`; its body
  carries `error` and the pending requests. `NewControlResponse` returns the
  response payload DTO by request subtype, such as `ControlInitializeResponse`.
- claudecode `BashInput.Timeout` decodes the `timeout` key Claude Code sends;
  it read `timeout_ms`, which is never set.
- claudecode accepts the Claude Code 2.1.346 fields in strict mode, including
  `written_at` on output messages, auto mode diagnostics, and tool result
  refusals and remedies. codex accepts the 0.177.3 thread, turn, and MCP status
  fields. anthropic decodes `tool_reference` content in tool results.
- Breaking: claudecode types the fields it kept as raw JSON:
  `AgentDefinition.MCPServers` is `[]AgentMCPServerSpec`,
  `ControlReqMcpSetServers.Servers` is `map[string]MCPServerConfig`,
  `ControlReqInitialize.Plugins` is `[]PluginConfig`,
  `ControlReqInitialize.SDKMcpServerConfigs` and `SDKMcpServerManifests` use
  `SDKMCPServerConfig` and `SDKMCPServerManifest`, `OutputSystemMsg.Key` is
  `*SessionKey`, `ControlReqCanUseTool.MatchedAskRule` is `*MatchedAskRule`,
  `ControlReqMcpCall` files are `MCPCallInputFile` and `MCPCallOutputFile`,
  and pending requests in control responses are `[]OutputControlRequestMsg`,
  with the new `PendingElicitationRequests`. Permission modes, including
  `ProviderOption.PermissionMode` and `ControlReqSetPermissionMode.Mode`, are
  `PermissionMode`.
- claudecode adds the `active_goal` output message (`OutputActiveGoalMsg`),
  `ControlReqInitialize.MCPServers` and `Settings`, `HookJSONOutput` for hook
  callback responses, and a response DTO from `NewControlResponse` for every
  control request subtype that has one.
- claudecode removes `zod_schema.py`: the 2.1.346 binary ships bytecode, so the
  Zod schemas are not readable. `extract_schema.py` now also checks control
  response payloads, hook payloads and input messages, and no longer skips
  fields kept as raw JSON.
- pi types the pi-subagents extension payloads: `SubagentDetails` for subagent
  tool results, `SubagentAsyncSnapshot` for the detached-run widget, and
  `SubagentToolArgs.WorkflowScript`.
- antigravity, opencode, and dsh type their tool names, the tool inputs carried
  in ACP `rawInput`, and, for antigravity and opencode, `ToolRawOutput`.
- pi `SubagentResult` reports each child's `Model` and `Thinking` level, and
  `SubagentWaitChildRun` its `Model`. opencode `TaskToolMetadata` types the
  task tool's `ToolRawOutput.Metadata`: the parent and child session IDs and
  the child's `ModelRef`.

- Anthropic model discovery accepts the `async_tools` capability in strict
  mode and exposes it as `anthropic.ModelCapabilities.AsyncTools`.
- DeepSeek model discovery accepts `client_metadata` in strict mode and
  exposes per-client badges in `deepseek.Model.ClientMetadata`.
- Mistral, OpenRouter, and Pollinations model discovery accept the latest
  catalog metadata in strict mode, including Mistral release dates and speech
  capabilities, OpenRouter persistent reasoning, and Pollinations media
  formats, constraints, and pricing.
- `list-models` prints each model summary on one line, including models with
  multiline descriptions.

- New provider `moss` for MOSI's MOSS-Live full-duplex voice model
  (`moss-live-1.1`) through `ConnectRealtime`. Set `MOSS_API_KEY`. The server
  detects turns; input is 16 kHz PCM16 and output is 24 kHz PCM16.
  `moss.RealtimeOption` selects 16 or 48 kHz output instead and replaces the
  WebSocket endpoint.
- `RealtimeOptionAudio.OutputLanguage` is the BCP 47 tag of the language the
  model replies in. moss sends it as `reply_language`, which forces the reply
  language; llamacpp as `audio.output.language`, which LFM3-Audio turns into
  "Speak in <language>." and a speech language; alibaba as
  `output_audio.language`, which conditions speech synthesis only; gemini as
  `speechConfig.languageCode`, which conditions the voice's language and
  accent only. gemini-4-live and gemini-3.8-live accepted every tag tried,
  including ones the docs do not list, such as fr-CA and haw. openaibase
  (openaichat, openairesponses) and mistral return `base.ErrNotSupported`
  naming the option.
  State the language in the instructions as well; retry without the option on
  `ErrNotSupported`. A primary language outside a provider's list, such as
  Dutch on moss, is `ErrNotSupported` too.
- Breaking: `openaibase.Nullable` moved to `base.Nullable`, so that other
  providers' DTOs can use it. Upgrade: replace `openaibase.Nullable[T]` with
  `base.Nullable[T]`.
- moss and alibaba export their realtime session as `RealtimeSession`. Its
  `SendRaw` writes one client message verbatim, as gemini, llamacpp and
  openaibase do; type assert the `ConnectRealtime` result to call it. On moss,
  the message is one JSON text frame. Both packages export their realtime wire
  DTOs. They carry the documented fields of the server events and of the
  commands the session sends; build other commands for `SendRaw`. Closed value
  sets are typed string enums, such as moss `ClientAction` and `ServerAction`
  and alibaba `RealtimeClientEvent` and `RealtimeServerEvent`. A field that
  events share with different value sets, such as moss `ServerData.Status`,
  stays a string and its doc names the enums.
- While recording, `websocketrecord.Recorder` forwards a peer's close status
  and reason to the other side, so a client sees why the provider ended the
  session instead of an abnormal closure. Replay is unchanged.
- Breaking: mistral exports its realtime transcription session as
  `RealtimeSession`, with `SendRaw` to write one client message verbatim; type
  assert the `ConnectRealtime` result to call it. The wire DTO of the session
  state that `session.created` and `session.updated` report is renamed from
  `RealtimeSession` to `RealtimeTranscriptionSession`, its client-python name.
  Upgrade: rename uses of `mistral.RealtimeSession` that read
  `RealtimeServerMessage.Session`.
- Breaking: realtime tools carry execution hints. `genai.RealtimeOptionTools.Tools`
  and `genai.RealtimeUpdate.Tools` hold `genai.RealtimeTool`, which embeds
  `genai.ToolDef` and adds two hints whose zero values keep the previous
  behavior. `ReadOnly` states that the tool does not change state, like MCP
  `readOnlyHint`. `Async` requests a call that does not block the reply: the
  turn may end with `RealtimeEventTurnDone` before its result, and sending the
  result starts a new response. moss declares an `Async` tool `async_query`
  with `read_only` when it is `ReadOnly` and `async_effect` otherwise. Every
  other tool is sync, and `ReadOnly` marks it `read_only`. gemini declares
  `Async` tools `NON_BLOCKING`. alibaba, llamacpp,
  openaichat and openairesponses ignore both hints, so the turn waits for the
  result. Upgrade: wrap each declaration, e.g.
  `[]genai.RealtimeTool{{ToolDef: def}}`, and pass the same slice to
  `adapters.RealtimeWithToolCallLoop`, which now takes `[]genai.RealtimeTool`.
  `smoke.RealtimeSessionFactory` receives `[]genai.RealtimeTool`.
- gemini `RealtimeOption.ResumeToolCalls` carries the calls still awaiting a
  result into a session resumed with `ResumeHandle`, so the results of
  `NON_BLOCKING` calls issued on the previous connection are accepted.
  Previously the resumed session rejected them as unknown calls.
- Breaking: `genai.RealtimeEventToolCallsCancelled` reports provider-cancelled
  tool calls in `RealtimeContent.ToolCallIDs`; stop them and drop their results.
  It replaces the gemini provider event `*gemini.ToolCallCancellation`, which is
  removed. moss maps `response.function_call.cancel_requested`, which follows
  the revision or cancellation of an async call, to it. A result batch for
  a cancelled call still fails with `*genai.RealtimeToolCallCancelledError`,
  now on moss too. Upgrade: replace a `RealtimeEventProvider` case that matches
  `*gemini.ToolCallCancellation` and reads `IDs` with a
  `RealtimeEventToolCallsCancelled` case that reads `Content.ToolCallIDs`.
- llamacpp, openaichat, openairesponses: `ConnectRealtime` accepts
  `genai.IncludeReasoning` and returns no reasoning, as the option documents
  for providers without reasoning output. It failed with
  `*base.ErrNotSupported`.
- Breaking: `base.ErrNotSupported.Options` names each rejected option, input or
  argument by its Go identifier without the package, as `GenOptionText.Seed`
  already did: realtime and transcription errors report names such as
  `RealtimeOptionAudio.InputFormat`, `RealtimeInputContent.Commit`,
  `RealtimeCancel`, `RealtimeUpdate.Voice`, `Doc.URL` and
  `Transcribe.language` instead of prose such as `input sample rate`, or
  package-qualified types such as `genai.ReasoningOutput`. Audio and video
  documents rejected by claudecode, openaichat and openairesponses report
  `Request.Doc`. Options is empty when the provider, model or server lacks the
  whole capability: alibaba realtime in US (Virginia) or with another model,
  mistral realtime without `RealtimeOptionTranscription`, and llama.cpp
  embeddings with `--pooling none`. Update code that matches the old strings.
- alibaba `ConnectRealtime` and openaichat generation accept
  `genai.IncludeReasoning` and return no reasoning. alibaba realtime failed
  with `*base.ErrNotSupported`; openaichat reported `IncludeReasoning` as an
  unsupported option.
- Breaking: genai uses roundtrippers v0.7.0. A custom `roundtrippers.RetryPolicy`
  passed through `genai.ProviderOptionTransportWrapper` must update its methods:
  `ShouldRetry` receives the request instead of its context, and `Backoff`
  receives the response and returns `false` to give up.
- All HTTP providers: a request returns the last error immediately when
  `Retry-After` exceeds the 60 seconds retry budget of `base.DefaultTransport` or
  the context deadline, instead of sleeping. Read the requested delay with
  `LastResponseHeaders`.
- All HTTP providers: `GET` requests, such as `ListModels`, are retried after HTTP
  500 and lost connections. Generation requests are not, because the server may
  have processed them.
- All HTTP providers: API keys are no longer sent when a redirect leaves the
  scheme, host or port of the request. Configure the final `https://` URL of a
  server that redirects from `http://`.
- All HTTP providers: the `*httpjson.Error` in a failed request carries the response headers. Read the requested
  delay with `roundtrippers.ParseRetryAfter(err.Header)`, which is safe with concurrent requests, unlike
  `LastResponseHeaders`. openairesponses WebSocket errors carry the headers that the error frame reports.
- openairesponses with Codex authentication: `HTTPClient().CloseIdleConnections()` closes the idle connections; it
  did nothing. `roundtrippers.Unwrap` now reaches the transport below the authentication.
- `websocketrecord` no longer records or replays the handshake response headers, so fixtures
  stop leaking cookies such as Cloudflare's `__cf_bm`. Upgrade: a fixture whose first line has
  `"dir":"="` now fails to load; delete that line.
