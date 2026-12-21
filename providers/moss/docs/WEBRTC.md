# MOSS Live over WebRTC: server-issued grants, client-held control

A browser or Android client carries the audio of `moss-live-1.1` while a server
that holds the API key obtains grants, posts the offer and controls the session
over the client's relay: `realtime_peer.go`, `playback.go`.

Researched 2026-12-19. The reference pages are in Chinese; quotes are
verbatim with translations marked "(tr.)". `OBSERVED` marks live sessions of
2026-12-20 and 2026-12-21, with Chromium and Pion clients whose data channels
a server drove. `UNVERIFIED` marks an inference or a missing source.

## Sources

- `W`: [MOSS-Live WebRTC reference](https://platform.moss.cn/docs/reference/moss-live-webrtc)
- `S`: [MOSS-Live WebSocket reference](https://platform.moss.cn/docs/reference/moss-live)
- `M`: [moss-live-1.1 model page](https://platform.moss.cn/docs/models/moss-live-1.1)
- `SDK`: npm `@mossai/mosslive` 0.2.0 (published 2026-12-16),
  `sdk/webrtc/public-rtc.js`, `rtclink.js`, `playback-rtc.js`,
  `docs/webrtc.md`, `examples/webrtc/server.mjs`.

## Signaling

All four endpoints are `POST` with JSON on `https://api.mosi.cn` and accept no
query parameters (W).

| Caller | Path | Credential |
| --- | --- | --- |
| server | `/v1/realtime/rtc/grants` | API key |
| browser | `/v1/realtime/rtc/offers` | `connect_credential` |
| server | `/v1/realtime/rtc/sessions/{session_id}/resume-grants` | API key, `control_credential` in the body |
| browser | `/v1/realtime/rtc/sessions/{session_id}/close` | `control_credential` |

- "长期 API Key 仅保存在业务服务端。" (tr.) The long-lived key stays on the
  server.
- Grant body: `model` (required), `user` (stable end-user ID, at most 256
  bytes; OBSERVED optional, for the resume grant too), `purpose`; at most 4 KiB,
  "仅提交列出的字段" (tr.) only the listed fields. No instructions, tools or
  voice.
- Grant response: `connect_credential` (single use, "与本次模型和用户绑定",
  bound to model and user, usually 120 s), `rtc_configuration` (TURN servers
  with credentials, `iceTransportPolicy: "relay"`, `bundlePolicy:
  "max-bundle"`; OBSERVED: the browser's default bundle policy works too) and
  `protocol` (`moss-live-rtc-v1`, `rtp-opus`,
  `rtp-three-channel-v1`, `trickle_ice: false`, `max_connection_seconds:
  3600`).
- Offer: `Authorization: Bearer <connect_credential>`, a required
  `Idempotency-Key` (1 to 128 bytes), body `{type: "offer", sdp,
  protocol_version}` with the SDP after candidate gathering (SDP at most
  256 KiB). The answer holds `sdp`, `session_id` (created here),
  `control_credential`, `max_connection_seconds` and
  `resume_window_seconds: 60`.
- Retries keep the same peer connection, credential, key and SDP; a new
  connection needs a new grant. OBSERVED: the offer of a resume can answer HTTP
  400 with the message `rtc_admission_pending`; the same request later returns
  the answer. The SDK also retries `rtc_offer_pending`.
- OBSERVED refusals of an offer: the API key as credential gives
  `invalid_connect_credential`; a second use of a credential with another key
  gives `connect_credential_used`; an SDP without relay candidates gives HTTP
  400 `unsupported_rtc_media`; too many connections give HTTP 429, code
  `106111008`, "task concurrency limit exceeded", without `Retry-After`. The
  last one persisted for minutes after earlier connections had closed.
- OBSERVED: each grant has its own TURN username and credential. The username
  starts with a time 2 h ahead, presumably its expiry.
- Proxying is documented: "代理需保留平台接口路径、Authorization、
  Idempotency-Key、响应状态、正文和 Retry-After。" (tr.) a proxy keeps path,
  Authorization, Idempotency-Key, status, body and Retry-After. The SDK's
  example server forwards all four endpoints, so it learns `session_id` and
  `control_credential`.
- Origin registration is not required "默认" (tr. by default); a 403 may cite
  the page origin. No IP binding is documented.

## No server control connection

- "control_credential: 用于恢复授权和HTTPS挂断。" (tr.) It serves resume
  grants and HTTPS hang-up only; the SDK uses it nowhere else.
- Server delegation is unavailable on WebRTC: "不支持 server" (W); the SDK
  throws `delegation_unavailable`.
- No WebSocket, HTTP event API or webhook observes or drives a WebRTC
  session. OBSERVED: the realtime WebSocket refuses the `control_credential`
  with HTTP 403, and one opened with the API key cannot `attach_session` to a
  live WebRTC session.
- Config, tool calls, captions and usage flow over the client's `control`
  channel and reach the server only through a client relay. The HTTPS close
  returns `{"state":"closed"}` without usage. OBSERVED: a channel that is still
  open then receives `session.closed` with the usage; a lost connection yields
  none. The close is idempotent.

## Data channels

The client creates three pre-negotiated channels before `createOffer` and
waits for all to open (W; SDK `rtclink.js`):

| ID | Label | Delivery | Carries |
| --- | --- | --- | --- |
| 0 | `control` | ordered, reliable | business JSON: config, captions, tools, hang-up, usage |
| 1 | `rtc-ctl` | ordered, reliable | playback ranges, interruption, playback-done acks |
| 2 | `telemetry` | unordered, `maxRetransmits: 0` | playback position |

- `control`: UTF-8 JSON with a top-level `action`, at most 256 KiB; binary
  frames close the connection. The first message must be `attach_session`,
  once per connection.
- `rtc-ctl` and `telemetry`: "本文未完整定义两条播放反馈通道的消息格式和确认
  时机，推荐交由 SDK 处理。" (tr.) The formats are not fully defined; use the
  SDK. Without them: "可能导致播放超时或已听字幕不完整" (tr.) playback timeouts
  or incomplete heard captions. "不要用 WSS 播放回执替代" (tr.) do not
  substitute WebSocket playback receipts. The protocol below is read from the
  SDK.

## Playback feedback protocol

MOSS scores each answer by what the user actually heard: the confirmed prefix
behind captions and barge-in. The client proves playback with sample counts on
the 48 kHz RTP clock; MOSS's pacer sends 20 ms packets. Sources: SDK
`sdk/webrtc/playback-rtc.js` (`RTCPlayback`), `rtclink.js`
(`enableAudioTiming`, `setPlaybackDestination`), `public-rtc.js`.

Negotiation: once channels open, the client sends
`rtc-ctl` `{"action":"rtc.timing","data":{"enabled":true,"mute_ack":true}}`.
`mute_ack` makes the pacer hold the next answer's audio until the client
acknowledges the mute boundary; without it the SDK keeps "the original gate".
OBSERVED without `mute_ack`: the next answer starts at the `until_sample` of the
second `rtc.mute`, with no client action.

OBSERVED on the server side:

- MOSS sends about 1.8 s of speech past the last `rtc.pos`, then silence. About
  15 s without progress ends the answer: `response.audio.stop` and
  `response.interrupted` with reason `playback_timeout`; the next answer still
  plays. A 10 s gap in the positions recovers, with `rtc.scope_gap` for the
  padding.
- Packet loss towards the TURN server also ends an answer, with the vendor SDK
  and with genai's record alike. Chromium's SCTP measures its round trip from
  positions that the channel abandoned, so its retransmission timer grew to 22 s;
  new positions wait in the data channel's `bufferedAmount` and MOSS sees none.
  Over UDP, answers completed at 50% uplink loss, failed often at 60% and mostly
  at 70%, while the answer's audio arrived whole. Over TURN/TLS the loss shows as
  a STUN round trip of 7 to 19 s: MOSS pads the answer with `rtc.scope_gap`, and
  ICE can stay `connected`.
- The positions decide this, not `rtc.timing`.
- A barge-in sends `rtc.mute`, then `response.audio.stop`, and waits about 0.5 s
  for `rtc.settle`. A settle sent at once from the last 100 ms report gave
  `response.interrupted` after 0.41 to 0.42 s. Waiting until the client muted
  its output missed the deadline.
- MOSS stops sending the interrupted answer by itself: at most 143 ms of it
  remained unplayed at the stop. Muting the client adds nothing.
- The confirmed text of an interrupted answer never exceeded what the client
  played, with the vendor SDK and with a server-side record.
- Chromium's counters advance while its `<audio>` element is muted. When they
  were reported as positions, two answers of 16 s and 22 s played to their end
  muted. When the reports stopped with the mute, as the SDK does, both timed out.
  genai reports them, so MOSS counts muted speech as heard.
- The counters also advance while the element is paused, or blocked from playing:
  answers of over 30 s completed. They stay at 0 when nothing renders the track,
  such as an `<audio>` element without `srcObject`: the answer times out after
  about 19 s.

Server markers, on `rtc-ctl` unless noted, keyed by `run_id` and `turn_id`:

| Message | Fields | Meaning |
| --- | --- | --- |
| `rtc.scope_start` | `start_sample`; capability flags `edge_stop`, `edge_position`, `output_gap` | an answer's audio starts at this RTP sample |
| `rtc.scope_gap` | `from_sample`, `until_sample` | pacer padding inside one answer |
| `rtc.scope_end` | `end_sample` | an answer's audio ends |
| `rtc.mute` | `from_sample`, `until_sample`, `ack_required` | first message freezes the old tail; the second announces the first packet after it |
| `stop_tts` or `response.audio.stop` (control) | | barge-in: stop playing this answer |
| `response.audio.done`, `response.ended`, `response.interrupted` (control) | | terminal states |

Client reports:

| Message | Channel | Fields | Sent when |
| --- | --- | --- | --- |
| `rtc.pos` | `telemetry` | receiver counters, `seq`, `scoped: true` | every 100 ms per audible answer |
| `rtc.settle` | `rtc-ctl` | counters, `kind` `finished` or `stopped` (or `confirmed_only: true`) | the heard position passes `end_sample`, or a stop is bound |
| `rtc.output_gap` | `rtc-ctl` | `from_sample`, `until_sample` | local output missed part of an answer |
| `rtc.unmuted` | `rtc-ctl` | `until_sample` | the receiver passed a `rtc.mute` boundary that required an ack |

The counters are standard W3C `inbound-rtp` audio statistics from
`RTCRtpReceiver.getStats()`: `jitterBufferEmittedCount`,
`removedSamplesForAcceleration`, `insertedSamplesForDeceleration`,
`concealedSamples`, `totalSamplesReceived`. The heard position is
`jitterBufferEmittedCount + removedSamplesForAcceleration -
insertedSamplesForDeceleration`, minus an exclusion for a packet straddling a
mute edge.

The ledger also needs local facts the statistics lack: whether output is
audible (audio graph running, output not muted), the output latency that
delays rendering after the jitter buffer, and when audibility changed. On
`stop_tts` the client mutes its output at once and unmutes when the receiver
passes the `rtc.mute` boundary. Missing an ack: "a dropped acknowledgement
parks a run until the service's watchdog ends it with playback_timeout"
(`rtclink.js`); an unacknowledged `rtc.mute` ends the SDK's call after 5 s.

Only two client actions are MOSS-specific in substance: muting and unmuting
output on command, and reporting receiver counters with audibility. Both are
provider-neutral primitives, so `playback.go` runs the ledger on the server from
relayed `rtc-ctl` messages and the counters. OBSERVED: answers completed with
up to 400 ms of added delay each way. UNVERIFIED: whether
`RTCRtpReceiver.getStats()` on Android's libwebrtc exposes all five counters.

## Tools and settings

- `session.update` sets instructions (16,000 characters), `persona`,
  `reply_language`, `tools` (up to 128; `sync`, `async_query`,
  `async_effect`), `scenario`, `idle_timeout_s`, `wake_policy`; partial
  updates, one outstanding at a time. Even defaults need
  `{"action":"session.update","session":{}}` and its confirmation. OBSERVED:
  MOSS drops the audio it receives before, without an error, and needs no
  `media.configure`. OBSERVED over the WebSocket: three updates sent back to
  back, the second one invalid, were each acknowledged, in order.
- `attach_session` fixes `memory_scope` and `delegation` (`none` or
  `client`) for the session.
- Tools: `response.function_call_arguments.done`, then
  `conversation.item.create` (`function_call_output`), then
  `response.create` with `call_ids`. OBSERVED: as over the WebSocket, only
  an async call carries `execution_mode`. OBSERVED over the WebSocket: a second
  `function_call_output` for one `call_id`, at once or 6 s later, gets the
  `conversation.item.created` of the first one, with the same item ID.

## Lifecycle

- Each connection lasts at most 3,600 s from `session_attached`. At the limit,
  MOSS warns with `session.closing`, `reconnect: true` (S). UNVERIFIED: that
  `session.closed` with the usage follows, as it does for the other ends. genai
  ends the session on it, or 10 s after the limit without it.

### Resume

genai does not implement a resume; these facts are for a future one.

- Resume within 60 s of the old connection stopping, not renewable: a resume
  grant, a new peer connection, a new offer and key. Requesting a resume
  grant may end the old connection. Each connection is admitted and billed
  separately. OBSERVED: the grant ends a live one with `session.closing`, reason
  `superseded`, `reconnect: true`, then `session.closed`.
- OBSERVED on the new connection: the same `session_id`, a new
  `control_credential`, sample counts from 0, and the conversation kept. It needs
  `attach_session` and `session.update` again. The result of a call issued on the
  old connection is accepted and answered in a new run. Tested 3 to 5 s after the
  loss; UNVERIFIED up to 60 s.
- OBSERVED: the last answer's `control_credential` still closes the session after
  a resume grant; the grant's `pending_control_credential` is valid only once
  its offer was answered.
- MOSS never sees the channel labels, since the channels are negotiated by ID.
  Labels that differ per connection would tell its relayed messages from those
  of the connection it replaces.

## Media, ICE and turns

- One `sendrecv` Opus audio transceiver at 48 kHz plus the application
  section; no video section. Video, screen share, interpretation and server
  delegation work only over WebSocket.
- "当前仅允许 TURN 中继" (tr.) TURN relay only, over UDP or TURN over TLS on
  TCP 443; the SDK rejects an SDP without a relay candidate. No trickle ICE.
- Server-side VAD with natural barge-in; tuning through
  `media.input.configure` (`vad_threshold`) and `scenario`.

## Limits and usage

- "WebRTC 面向所有开发者开放。每个用户在 MOSS-Live-1.1 下最多同时保持 3 条连接，
  WebSocket 和 WebRTC 共享该额度。" (tr.) Open to all developers; 3 concurrent
  connections per user, shared with WebSocket. Whether "user" is the account
  or the grant's `user` is UNVERIFIED.
- Documented clients: desktop Chrome and Safari. Android is not mentioned.
  OBSERVED: a Pion client works.
- `session.closed` carries one connection's usage (`audio_duration_ms`,
  `video_duration_ms`, `web_search_count`); sum receipts across resumes. No
  API queries usage. OBSERVED: `audio_duration_ms` is the time from
  `session_attached` to `session.closed` within 10 ms, silence included.

## Not found

- Any server-side observe or control channel for WebRTC sessions.
- TTLs of `control_credential` and the TURN credentials; IP binding.
- A full `rtc-ctl` and `telemetry` specification.
- Support for native Android clients.
