# Gemini Live Interactions over WebRTC: tools and context ride the client's data channel

Evidence behind `LivePeer` in [live_peer.go](../live_peer.go), where a
browser or Android client carries the audio of a Live Interactions model
(`gemini-live-1`, `gemini-live-duplex-1`) and a server holding the API key
creates the interaction and signals. genai serves only `gemini-live-duplex-1`
over Live Interactions. `BidiGenerateContent` has no WebRTC.

Researched 2026-12-19. `OBSERVED` marks a live probe result (see
[Live probes](#live-probes)); `UNVERIFIED` marks an inference or a missing
source.

## Sources

- `D-LI`: [Live Interactions API](https://aistudio.google.com/docs/live-api/live-interactions),
  `D-DX`: [Gemini Live Duplex 1](https://aistudio.google.com/docs/live-api/duplex),
  `D-M1`: [Gemini Live 1](https://aistudio.google.com/docs/models/gemini-live-1),
  `D-RL`: [rate limits](https://aistudio.google.com/docs/rate-limits.md).
  Fetched as raw HTML, so quotes are verbatim.
- `JS`: [googleapis/js-genai](https://github.com/googleapis/js-genai) commit
  `0731281`, `src/_interactions_webrtc.ts`: the only SDK with WebRTC.
  [python-genai](https://github.com/googleapis/python-genai) `ff3167c` claims
  WebRTC in its changelog but has only WebSocket code;
  [go-genai](https://github.com/googleapis/go-genai) `bae4ccb` has neither
  auth tokens nor the live WebSocket.
- `EX`: [gemini-live-api-examples](https://github.com/google-gemini/gemini-live-api-examples)
  commit `ba0ce42`.
- The [interactions API reference](https://aistudio.google.com/api-reference/interactions-api)
  documents none of the live endpoints.

## Signaling

- `POST /v1beta/interactions` (API key only) creates the interaction with
  `model`, `"store": false` (required), `system_instruction`, `tools`,
  `generation_config` and optional silent `input` history. It returns `id`.
- `POST /v1beta/interactions/{id}:webrtc` with `{"offer_sdp": "..."}` returns
  `{"answer_sdp": "..."}`; JS sends and reads nothing else. No connect frame
  follows: the ID is in the URL.
- Credential: "`auth_token` or API key" (D-LI REST table). JS sends either in
  `x-goog-api-key`; a unit test sends a plain API key unchanged. The REST
  example uses `?auth_token=`.
- Tokens: `POST /v1beta/interactions/{id}/auth_tokens` with optional
  `expire_time` (30 min default, 20 h max), reusable for reconnects,
  revocable with `DELETE`. Nothing binds a token or the exchange to an IP,
  origin or device.
- No official sample forwards a client's offer from a server; all post from
  the browser with a token. OBSERVED: an offer posted by a server with the
  API key gets an answer, and the client's media connects.
- UNVERIFIED: a server posting with its API key makes an API-key session.
  Only those accept `interaction.update`: it "is rejected
  (`PERMISSION_DENIED`) on `auth_tokens/...` sessions across both WebRTC and
  WebSocket."
- Errors: 429 on handshakes over the concurrency cap; 400 when
  `vad_mode: "manual"`.

## Data channel

- The client creates `events` before `createOffer` "so the SCTP m-line is
  included in the offer SDP" (JS). JS also accepts a server-opened channel
  labelled `events` or empty. OBSERVED: the server opens its own ordered
  channel labelled `events` (stream 1; the client's is stream 0) and sends
  every server event on it as a binary message; it reads client events, sent
  as text, from the client's channel.
- UTF-8 JSON, one event per message or a batch `{"events": [...]}`, at most
  `pc.sctp.maxMessageSize` (64 KiB fallback). OBSERVED: the answer sets
  `a=max-message-size:262144`.
- Client events allowed: `input` (`gemini-live-1` only),
  `input.video.append`, `function_result`, `interaction.update`,
  `interaction.complete`, `interaction.cancel`, `interaction.disconnect`.
  `input.audio.*` is rejected: audio is Opus RTP.
- Server events: transcripts, `interaction.connected`,
  `interaction.status_update`, `function_call`, `step.*`, `error`,
  `interaction.requires_reconnection`; `output.interrupted` on
  `gemini-live-1` only.
- Usage: `usage_update` is documented for `gemini-live-1` with no transport
  restriction and handled in EX's WebRTC sample, but missing from the JS event
  union, with an undocumented payload (UNVERIFIED on the wire). Duplex reports
  usage on `interaction.status_update` about every 15 s, at some turn changes
  and after `interaction.disconnect`, and on `interaction.completed`. OBSERVED
  2026-12-21: each connection counts from zero. An interaction reported
  `total_audio_seconds` 15 then 30 on a first connection of 35 s, 15 then 19 on
  a second of 20 s ended with `interaction.disconnect`, and 6 on a third of 6 s.
  Token counts restart too. The time after the last report of a connection
  dropped without `interaction.disconnect` was never reported; whether Google
  bills it is unknown.
- OBSERVED: `output.audio.start` (`audio/pcm;rate=24000`) and
  `output.audio.stop` arrive on the channel without `output.audio.append`;
  the audio is RTP.

## No server control connection

"**Single active client:** Each live `interaction.id` allows one attached
transport at a time. Wait for the previous connection to close or detach
before reconnecting." (D-LI). No sideband exists, so a server cannot attach a
WebSocket while the client's WebRTC leg is attached. Tools, context and usage
reach the server only if the client relays them. OBSERVED:
`POST /v1beta/interactions/{id}/cancel` on an idle live interaction returns
400 `{"error":{"message":"Cancelling this interaction is not supported.","code":"invalid_request"}}`,
and the interaction still accepts an offer afterwards. `GET` and `DELETE` are
UNVERIFIED.

## Tools and settings

- Tools are declared at creation; `function_call` (`call_id`, `name`,
  `arguments`) arrives on the channel and `function_result` (`call_id`,
  `name`, `is_error`, `result`) returns on it, asynchronously. Keep tools
  under about 15 to 20 s; running tools continue through barge-in and no
  cancellation event exists (D-DX).
- `generation_config`: `speech_config`, `thinking_level`, `audio_config`
  (VAD tuning, `standby_config`), `transcription_config`,
  `proactivity_config`, `max_output_tokens`.
- `interaction.update` overwrites only `system_instruction` or `tools`
  (`gemini-live-1`) or custom-function `tools` (duplex), on API-key sessions.
  Voice, thinking level and VAD cannot change after creation.

## Reconnection

- "Before closing a connection cleanly (WebSocket code `1000`, or DataChannel
  close over WebRTC), the server sends an `interaction.requires_reconnection`
  event." Legs drain within 60 minutes, often sooner.
- "Reconnection is **client-driven**": a new `RTCPeerConnection` and a fresh
  offer to the same `{id}:webrtc`, with the same token until it expires.
  OBSERVED with the API key: a new offer is answered after the client sent
  `interaction.disconnect` and closed its connection, and 0.7 s after it
  closed its connection without detaching. Each leg starts with
  `interaction.connected`; an output audio stream open on the previous leg
  continues without a new `output.audio.start`.
- State lasts up to 24 h; `gemini-live-1` keeps a detached session for 1 h;
  duplex ends after a 60 s `session_idle_timeout`.
- UNVERIFIED: whether output events lost during a drain are replayed.

## Media, ICE and turns

- "Native RTP Opus tracks (`MediaStream`) with built-in jitter buffering, echo
  handling, and continuous silence framing." No RTP rate or `fmtp` is
  documented.
- No ICE servers are returned and Google documents no TURN. JS sets no default
  STUN and posts the offer right after `setLocalDescription`, without waiting
  for gathering.
- OBSERVED: Google answers as an ICE-lite peer (`a=ice-lite`,
  `a=setup:passive`) with public candidates only: UDP 3478, TCP 19305
  (passive) and `ssltcp` 443, each over IPv4 and IPv6. The client initiates
  every connectivity check, so Google learns its NAT mapping as a
  peer-reflexive candidate and a client needs neither STUN nor TURN. Tested
  from a Docker bridge NAT behind a residential ISP NAT, with host candidates
  only: the UDP pair connected in about 230 ms. Also tested from a host on a
  phone's mobile data hotspot: both the first connection and a reconnection
  with a new offer connected, in 0.9 s and 1.0 s from the answer.
  UNVERIFIED: the TCP and 443 fallbacks where UDP is blocked.
- OBSERVED: Opus 48 kHz stereo with `minptime=10;useinbandfec=1`; G722, PCMU
  and PCMA are also accepted. The answer carries `a=ice-options:trickle`, yet
  the offer with gathered candidates and `a=end-of-candidates` connects.
- WebRTC allows automatic VAD only; mute with `track.enabled = false`.
- Video: a native track or 1 FPS JPEG frames on the channel, about 48 KiB
  each; faster frames are dropped silently.

## Limits

- Concurrent sessions (D-RL): `gemini-live-1` 5 on Free, 100 / 250 / 1,000 on
  paid tiers 1 to 3; duplex 1 / 10 / 25 / 50. EX's README and gemini-skills
  still state paid-only 10 / 25 / 50; the docs are newer.
- Duplex WebRTC sessions with no conversation bill a 15 s minimum.
- Gemini API only; JS refuses Vertex AI.

## Not found

- Any statement for or against posting the offer from a server.
- TURN, ICE restart.
- The `usage_update` schema over WebRTC; output replay across a reconnect.

## Live probes

Run 2026-12-19 against `gemini-live-duplex-1` with a pion/webrtc v4.2.29
client sending Opus silence, from the NATed host above; four sessions of
about 10 s. The interaction ID is shown as `{id}`.

1. `POST /v1beta/interactions` with `x-goog-api-key` and
   `{"model":"gemini-live-duplex-1","store":false,"system_instruction":"..."}`
   returns 200 `{"id":"{id}","model":"gemini-live-duplex-1","object":"interaction","status":"idle"}`.
2. `POST /v1beta/interactions/{id}:webrtc` with `x-goog-api-key` and
   `{"offer_sdp":"..."}` returns 200 `{"answer_sdp":"..."}` in 160 to 290 ms.
   ICE connects about 230 ms later, the channel opens at about 600 ms and
   RTP audio flows: 362 packets in 8 s.
3. Server channel events, in order: `{"event_type":"interaction.connected"}`,
   `{"event_type":"output.audio.start","stream_id":"out_0","mime_type":"audio/pcm;rate=24000"}`,
   then after the client's `interaction.disconnect`:
   `{"interaction_id":"{id}","status":"idle","usage":{"total_audio_seconds":7},"event_type":"interaction.status_update"}`.
   On the next leg, after the client's `interaction.complete`:
   `{"event_type":"output.audio.stop","stream_id":"out_0"}` and
   `{"usage":{"total_audio_seconds":5},"event_type":"interaction.completed"}`,
   then the server closes the connection.
4. Cancellation, above, returns 400.
5. genai's `LivePeer` end to end: `PrepareRealtimePeer`, `Answer`, a relayed
   `Session`, a second `Answer` after the client dropped its connection, and
   `Close` sending `interaction.complete` through the relay. genai sends
   gzip-compressed request bodies, which both endpoints accept.
