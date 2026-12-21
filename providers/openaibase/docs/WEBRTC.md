# OpenAI Realtime over WebRTC: the server signals and controls the call over a sideband

Research behind the WebRTC transport of `gpt-realtime-*` sessions, where a
browser or Android client carries the audio and a server holding the API key
signals and controls the call. [realtime_peer.go](../realtime_peer.go)
implements it as `Client.PrepareRealtimePeer`: an offer without a data channel,
posted with the session configuration, and a media-less session over the
sideband. It does not implement WARP. GPT-Live (`/v1/live/sessions`) is covered
in [openairesponses/docs/WEBRTC.md](../../openairesponses/docs/WEBRTC.md).

Researched 2026-12-19. `OBSERVED` marks a result of the live probe below;
`UNVERIFIED` marks an inference or a missing source.

## Sources

- `SDK`: [openai-go](https://github.com/openai/openai-go) v4.14.0, commit
  `79c5e0c`; `SPEC` is its `api_reference/openapi.transformed.yml`.
- Guides, fetched as raw Markdown:
  [voice-webrtc.md](https://developers.openai.com/api/docs/guides/voice-webrtc.md),
  [voice-server-controls.md](https://developers.openai.com/api/docs/guides/voice-server-controls.md),
  [realtime-conversations.md](https://developers.openai.com/api/docs/guides/realtime-conversations.md),
  [realtime-webrtc-warp.md](https://developers.openai.com/api/docs/guides/realtime-webrtc-warp.md).
- Probe, 2026-12-20: four `gpt-realtime-2.1-mini` calls from a Pion client whose
  offer a server posted. The first compared the client's `oai-events` channel
  with the sideband; the second offered no data channel; the last two queued a
  reply behind another.

## Signaling

- The server posts the client's offer with its standard API key: "The server
  combines that SDP with its session configuration in a multipart form and
  sends that to the OpenAI Realtime API, authenticating it with its standard
  API key." (voice-webrtc.md)
- `POST /v1/realtime/calls`, `multipart/form-data` with parts `sdp`
  (`application/sdp`) and `session` (`application/json`, a
  `RealtimeSessionCreateRequest`). SDK `realtime/call.go` `CallService.New`
  and `CallNewParams`. OBSERVED: `session` accepts the `audio.input.format` and
  `audio.output.format` of a WebSocket session (`audio/pcm`, 24 kHz).
- `201 Created`: the body is the answer SDP; the `Location` header holds the
  call ID, for example `/v1/realtime/calls/rtc_123456`. OBSERVED: `Location` is
  a path without a host, and the content type is `text/plain`.
- Alternative: a client posts `application/sdp` alone with an ephemeral secret
  from `POST /v1/realtime/client_secrets` (TTL 10 to 7200 s, default 600).
  Not needed when the server signals.
- Optional `OpenAI-Safety-Identifier` header from the server.

## Data channels

- The client creates `oai-events` before `createOffer`; the server opens none.
- The channel carries the full Realtime JSON event protocol. Audio rides RTP.
- No permission filter exists for the client's channel. OBSERVED: a
  `session.update` the client sent on it replaced the server's instructions.
- OBSERVED: the channel is optional. A call whose offer has no `m=application`
  section connects, and the sideband gets every event and controls it in full.
  The client then has no way to send commands.
- WARP: a pre-negotiated channel (`negotiated: true, id: N`) with
  `POST /v1/realtime/calls?dcid=N` (realtime-webrtc-warp.md).

## Server control: the sideband

- `wss://api.openai.com/v1/realtime?call_id={call_id}` with
  `Authorization: Bearer <API key>`. SDK: `client.Realtime.Connect` with
  `option.WithQuery("call_id", id)`; its automatic recovery refuses `call_id`
  (`realtime/realtime_websocket.go`).
- OBSERVED: it attaches right after the `201`, before the client applies the
  answer, and `session.update` works from then on.
- OBSERVED: while attached, it receives every event the data channel receives,
  with the same `event_id`:

  | Event | Data channel | Sideband |
  | --- | --- | --- |
  | `session.created`, and all events before the attach | yes | no; nothing is replayed |
  | `session.updated`, from either connection | yes | yes |
  | `conversation.item.*`, `input_audio_transcription.*`, `truncated` | yes | yes |
  | `response.*`: transcripts, function calls, `response.done` with usage | yes | yes |
  | `input_audio_buffer.speech_started`, `speech_stopped`, `committed` | yes | yes |
  | `output_audio_buffer.started`, `stopped`, `cleared` | yes | yes |
  | `rate_limits.updated` | yes | yes |
  | `error`, caused by either connection | yes | yes |
  | `response.output_audio.delta` | no | no |

- OBSERVED: it can send `session.update`, `conversation.item.create` (text and
  `function_call_output`), `response.create`, `response.cancel`,
  `output_audio_buffer.clear` and, with `turn_detection: null`,
  `input_audio_buffer.commit`, which commits the audio the client streamed.
- OBSERVED: a second sideband attaches while the first is open. Closing a
  sideband leaves the call running. The maximum per call was not found.
- End the call: `POST /v1/realtime/calls/{call_id}/hangup`, which works for
  SIP and WebRTC calls. OBSERVED: `200` with an empty body; the peer connection
  closes within 0.5 s and the sideband about 2 s later, without a close frame.
  Hanging up an ended call, or attaching to it, returns `404`. `session.close`
  is rejected: it is "only supported for translation sessions".

## Tools and settings

- Tools are session config (`tools`, `tool_choice`) set in the `session` part
  or later through `session.update` on either connection. Function calls
  arrive as items; results go back as `conversation.item.create`
  (`function_call_output`) and `response.create`.
- "Most session properties can be updated at any time, except for the `voice`
  the model uses for audio output, after the model has responded with audio
  once during the session." (realtime-conversations.md)

## Media, ICE and turns

- OBSERVED: the answer is ICE-lite, prefers Opus 48 kHz stereo over PCMU and
  PCMA, and carries host candidates on UDP 3478 and ICE-TCP 443. No ICE servers
  are returned; the samples use `new RTCPeerConnection()` without `iceServers`.
- Turn detection `server_vad`, `semantic_vad` or `null`. Push-to-talk uses
  `turn_detection: null` with `input_audio_buffer.commit` and
  `output_audio_buffer.clear`. `output_audio_buffer.*` events exist only on
  WebRTC and SIP.
- OBSERVED: `response.done` arrives before the reply finished playing, 13 s
  before the end of one 15 s reply: OpenAI generates faster than real time and
  paces the RTP. A response created meanwhile plays after the buffered audio.
- OBSERVED: `output_audio_buffer.stopped` and `cleared` name the response that
  plays last or was playing. A reply that follows another without a gap gets no
  `started` of its own, and one that starts after the buffer drained gets
  `started` with no `stopped` for the previous reply. One reply can get
  `started` twice.
- OBSERVED: clearing the buffer while a reply plays also drops the replies
  queued behind it, though the one `cleared` event names only the playing
  one. `conversation.item.truncated` follows for each dropped item, with
  `audio_end_ms` 0 for the queued ones. Clearing an empty buffer sends no
  event.
- OBSERVED: user speech over a reply sends `speech_started`,
  `output_audio_buffer.cleared`, `response.done` with status `cancelled` when
  the response was still generating, and `conversation.item.truncated` with the
  audio sent so far.
- OBSERVED: `response.cancel` stops the generation, but the audio already
  generated keeps playing until `output_audio_buffer.clear`, which also
  truncates the conversation. Without an active response, `response.cancel`
  returns the error `response_cancel_not_active`, carrying its `event_id`.

## Lifecycle and limits

- No resume or ICE restart is documented. A lost call ends.
- Sessions last at most 60 minutes.
- Concurrent session limits: not found.

## Not found

- Maximum sidebands per call.
- TURN guidance.
