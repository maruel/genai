# GPT-Live over WebRTC: the server signals, attaches a sideband and locks the client channel

Research behind the WebRTC transport of GPT-Live (`gpt-live-*`) sessions,
where a browser or Android client carries the audio and a server holding the
project API key signals and controls the session.
[live_peer.go](../live_peer.go) implements it as `Client.PrepareRealtimePeer`:
a locked `oai-events` channel, the offer posted with the session
configuration, and a media-less session over the sideband. It does not
implement video, standby (`wake_policy`), Instant Connect or recovery by fork.
The older Realtime API is covered in
[openaibase/docs/WEBRTC.md](../../openaibase/docs/WEBRTC.md).

Researched 2026-12-19. `UNVERIFIED` marks an inference or a missing source.

## Sources

- `SDK`: [openai-go](https://github.com/openai/openai-go) v4.14.0, commit
  `79c5e0c`; `SPEC` is its `api_reference/openapi.transformed.yml`.
- Guides, fetched as raw Markdown:
  [live.md](https://developers.openai.com/api/docs/guides/live.md),
  [voice-webrtc.md](https://developers.openai.com/api/docs/guides/voice-webrtc.md),
  [voice-server-controls.md](https://developers.openai.com/api/docs/guides/voice-server-controls.md),
  [live-conversations.md](https://developers.openai.com/api/docs/guides/live-conversations.md),
  [live-delegation.md](https://developers.openai.com/api/docs/guides/live-delegation.md),
  [voice-latency-cost.md](https://developers.openai.com/api/docs/guides/voice-latency-cost.md),
  [model-gpt-live-1.2.md](https://developers.openai.com/api/docs/models/gpt-live-1.2.md).

## Signaling

- The server posts with the project API key: "your application server
  exchanges it for an answer with `POST /v1/live/sessions`, using the project
  API key. Keep the key and session configuration on your trusted server."
  (voice-webrtc.md). No ephemeral-secret flow exists for Live.
- Request, `application/json`:
  `{"session": MediaSessionConfig, "transport": {"type": "webrtc", "sdp": "<offer>"}}`.
  SDK `live/live.go` `LiveService.New` and `LiveNewParams`. The model is
  required in `session`; Live rejects query parameters.
- "The request starts the session; do not send session.start again on the
  data channel or sideband." (SPEC `LiveSessionCreateRequest`)
- `201`: `{"session": {"id": "live_123"}, "transport": {"type": "webrtc", "sdp": "<answer>"}}`.
  Errors 400, 413, 429, 500, 503.
- WebRTC requests omit `audio.format`.
- Billing: creating a WebRTC session bills 15 s at initialization, counted
  toward its duration (voice-latency-cost.md).
- The `live.transport.connected` webhook also fires for direct
  `POST /v1/live/sessions`, with `data.session_id`.

## Data channels and client lock-down

- The client adds its microphone track, optionally a `sendonly` video
  transceiver (H.264), and creates the `oai-events` data channel before
  `createOffer`. The server opens none.
- The channel carries JSON events "for transcripts, session updates, and
  delegated work". Audio rides RTP: "Do not send `session.input_audio.append`
  or expect `session.output_audio.delta` on the data channel."
- The server restricts the client at creation with
  `session.client.data_channel.allowed_client_events` and
  `allowed_server_events`: `"all"`, a list, or `[]` for none. "Startup-only
  capabilities for an untrusted frontend attached to a unified WebRTC session.
  Trusted sideband connections are unaffected." (SDK `live/live.go`
  `DataChannelConfigParam`)

## Server control: the sideband

- `wss://api.openai.com/v1/live/sessions/{session_id}/attach` with the project
  key that created the session; add `graceful_close=false` so closing the
  sideband leaves the session running (SDK `live/README.md`). Retry briefly on
  `503`.
- Commands (SDK `live/sideband.go` `ConnectClientEventUnionParam`):
  `session.update`, `session.input_audio.mute`/`unmute`,
  `session.instructions.append`, `session.thinking.append`,
  `session.commentary.append`, `response.item.create`, `response.create`,
  `decision.*`, `transport.dtmf.send`, `session.close`. Not `session.start` or
  input audio.
- Events (`ConnectServerEventUnion`): `session.started`/`updated`, input and
  output transcript deltas, `session.delegation.created`, `response.event`
  (nested Responses stream with function calls and backend usage),
  `session.usage.updated`, `session.paused`/`resumed`, reflected input and
  output audio (PCM16 24 kHz), `session.closed` with the final usage, `error`.
  The sideband sees more than the data channel, and data channel filters do
  not apply to it.
- "Each time you attach, the sideband first replays events from the preceding
  3 seconds"; deduplicate by `event_id`.
- Both connections share the session: "If both connections receive a
  function-call event, execute the function once." (voice-server-controls.md)

## Tools

- GPT-Live delegates instead of calling functions. The mode is fixed at
  creation: `client` (default), `responses` or `decisions`.
- Responses delegation: OpenAI runs the backend model
  (`delegation.responses.{model, instructions, tools, ...}`); custom function
  calls arrive in `response.event` (`response.output_item.done` with
  `call_id`, `name`, `arguments`); results return as `response.item.create`
  (`function_call_output`) then `response.create`. Either connection may
  return them; with the client channel locked, only the sideband does.
- Client delegation: `session.delegation.created` carries no task text; the
  server answers with `session.commentary.append` or
  `session.thinking.append` (500 tokens each).

## Settings

- Startup-only: `model`, `instructions` (16,384 tokens), voice,
  `speech_eagerness`, `store`, `input` history (128 messages, 8,192 tokens),
  delegation mode, `include_input_audio`, `client.data_channel`,
  `wake_policy`, `idle_timeout_s`, `safety_identifier`.
- `session.update` accepts only `delegation` settings and `triggers`; switching
  the delegation mode fails with `immutable_field_update`.
- Runtime context goes through the 500-token appends.

## Lifecycle

- No primary-transport resume: "Explicit reconnect opens a new socket with
  fresh credentials; it does not replay commands or restore the Live session."
  A lost connection closes the session with `connection_lost`.
- Recovery: fork a stored session with `POST /v1/live/sessions/{id}/fork`
  (needs `store: true`, project storage, non-ZDR, a finalized recording; kept
  30 days) or start a new session seeded with history.
- WebRTC standby: `wake_policy.type: "speech"` with `idle_timeout_s` 5 to 60
  emits `session.paused`/`resumed`; standby bills $0.02/min against
  $0.05/min active (model-gpt-live-1.2.md).
- One primary connection plus sidebands.

## Media and ICE

- The codec is negotiated in SDP; no Live answer example shows it.
- No ICE servers are returned. No `turn_detection`: GPT-Live is full duplex,
  tuned by `speech_eagerness`; mute with `session.input_audio.mute`.

## Instant Connect

`POST /v1/live/connections` is documented (voice-webrtc.md) but absent from
the SDK and SPEC. It returns a refreshable ticket with the answer and no
session ID. Without `session`, the server learns the session ID from the
`live.transport.connected` webhook and must start the session over the
sideband within 30 s, which keeps instructions and history off the client.

## Not found

- Live maximum session duration and concurrent session limits.
- Maximum sidebands per session.
- Whether `POST /v1/live/sessions/{id}/hangup` ends a WebRTC session; it is
  documented for SIP.
