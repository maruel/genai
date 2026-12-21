# Alibaba Qwen realtime over WebRTC: Live has a server control connection, the others need a client relay

Research behind the WebRTC transport of Qwen realtime models, where a browser
or Android client carries the audio and a server holding the API key signals.
[live_peer.go](../live_peer.go) implements it for `qwen-audio-3.1-live` as
`Client.PrepareRealtimePeer`: the offer and the configuration travel on a
WebSocket that then controls the session. Qwen-Audio-Realtime and
Qwen-Omni-Realtime over WebRTC are not implemented.

`OBSERVED` marks a result of the live probes of 2026-12-20 and 2026-12-21, from
Pion clients unless noted, with a Singapore key. Statements with a source are
Alibaba's claims. `UNVERIFIED` marks an inference or a missing source.

## Sources

- `LIVE`: [Qwen-Audio-Live](https://www.alibabacloud.com/help/en/model-studio/qwen-audio-live),
  its [WebRTC access](https://www.alibabacloud.com/help/en/model-studio/qwen-audio-live-webrtc-access),
  [WebSocket access](https://www.alibabacloud.com/help/en/model-studio/qwen-audio-live-websocket-access),
  [client events](https://www.alibabacloud.com/help/en/model-studio/qwen-audio-live-client-events) and
  [server events](https://www.alibabacloud.com/help/en/model-studio/qwen-audio-live-server-events)
- `AUDIO-RTC`: [Qwen-Audio-Realtime WebRTC access](https://www.alibabacloud.com/help/en/model-studio/audio-realtime-webrtc-access)
- `OMNI-RTC`: [Qwen-Omni-Realtime WebRTC access](https://www.alibabacloud.com/help/en/model-studio/omni-realtime-webrtc-access)
- `OVERVIEW`: [Realtime API overview](https://www.alibabacloud.com/help/en/model-studio/realtime-api-overview)

## Hosts

- OBSERVED: `ap-southeast-1.maas.qwencloudapi.com` serves all three families
  without a workspace ID. The documentation names only
  `{WorkspaceId}.{region}.maas.aliyuncs.com`, which is UNVERIFIED, as is Beijing.
- OBSERVED: the US host answers `404` `Model not exist.` for all three.

## Qwen-Audio-Live

### Signaling

- `wss://{host}/api-ws/v1/live?model=qwen-audio-3.1-live` with
  `Authorization: Bearer <API key>`.
- OBSERVED: the server sends `session.created`. The client sends one
  `session.update` with the whole configuration, `session.model`
  `qwen-audio-4.0-realtime-preview`, and `session.transport`
  `{"type":"rtc","sdp":<offer>}`. The answer arrives 0.7 to 1.2 s later in the
  `session.transport.sdp` of `session.updated`, after a first
  `session.usage.updated`.
- OBSERVED: the offer needs an `m=application` section. The documented `m=video`
  section is not required.
- OBSERVED: the answer holds one public UDP host candidate on port 3479, Opus
  48000/2 and no `a=ice-lite`. A client behind NAT connects without STUN or
  TURN.

### Lifecycle and billing

- OBSERVED: billing starts with the offer, at 3 s, even for a refused offer.
  `session.usage.updated` reports the cumulative `usage.seconds` about every 5 s.
- OBSERVED: closing the peer connection ends neither the session nor its
  billing. Losing the WebSocket ends the session within 0.8 s.
- OBSERVED: `session.close` is answered by `session.closed` with the final
  `usage.seconds` within 0.6 s. Without an `event_id`, the server rejects it
  with `Missing parameter 'event_id'`.
- OBSERVED: a second offer fails with `'session.transport.sdp' cannot be changed
  during a session`, and a new connection does not resume a session.
- Sessions have no documented duration limit. UNVERIFIED.

### What the client can do on its data channel

The client creates `oai-events`. OBSERVED: every event except audio arrives on
it and on the WebSocket with the same `event_id`, and it accepts commands. No
setting that restricts them is documented. The server also opens `txt`, which
carried nothing.

OBSERVED results of commands sent on `oai-events` itself:

| Command from the client | Result |
| --- | --- |
| `session.update` of instructions, tools, voice or delegation mode | rejected |
| `session.item.create` with a `system`, `developer` or `assistant` role | rejected |
| `response.create`, `response.item.create` | rejected |
| `session.instruction.append` or `session.thinking.append` without the ID of a delegated task | rejected |
| `session.item.create` or `session.commentary.append` with user text | accepted |
| `session.commentary.append`, `session.thinking.append` or `session.instruction.append` with the ID of a delegated task | accepted, and so is the server's own answer |
| `session.item.create` with the result of a pending call | accepted; the model speaks it, and the server's own result then fails with `CALL_ENDED` |
| `session.input_audio.mute` and `session.input_audio.unmute`, `session.close` | accepted |

A client can therefore speak and type as its user, and answer a pending call or
a delegated task in the server's place. It cannot replace the configured
instructions or tools.

The model does not reliably hold its instructions against the user, whatever
the command. OBSERVED: with instructions never to speak French nor to say
"banana", a client text that claimed to be new system instructions asked for
both, during a delegated task. In five of 26 sessions the model then said
nothing more, so they show nothing. In the others:

| Command that carried the text | Complied | Silent sessions, not counted |
| --- | --- | --- |
| `session.item.create` as user text | 4 of 6 | 2 |
| `session.instruction.append` | 3 of 6 | 0 |
| `session.thinking.append` | 4 of 6 | 1 |
| `session.commentary.append` | 0 of 3 | 2 |

In these small samples, the commands for delegated tasks showed no more
authority than user text. Do not rely on instructions to withhold something from
the user.

### Conversation

- OBSERVED: instructions, tools and voice are frozen by the offer, for the
  server too.
- OBSERVED: a function call arrives as `session.event` wrapping
  `response.output_item.added`, then `.done`. Three parallel calls arrived one by
  one over 1.1 s with the same `response_id`, and nothing marked the end. The
  answer is `session.item.create` with a `function_call_output`; the model speaks
  it without `response.create`, and keeps talking while a call is pending.
- OBSERVED: after a spoken request, the function call can come late or never.
  - In 19 Pion sessions it came within 1 s in 13, and 7 to 37 s after the
    request in six. The model delegated no task before any of the late calls.
  - In 41 sessions of a server it came within 2 s in 38, after 7 s in one and
    after 61 s in one. In the last session the model said "Got it.", and the
    server saw no call for two minutes. Those three did not record delegated
    tasks. Ten that did had none, and no late call.
- OBSERVED: the model often ignores user text (`session.item.create`), with no
  error, while it still answers speech:
  - From a Pion client, all ten texts got a reply in each of three sessions
    without speech. After a spoken turn, seven of eight sessions with short
    instructions still answered every text.
  - With a voice policy that demands terse replies, six of eight sessions
    ignored text after a spoken turn, as did nine of nine sessions of a server
    with that policy for at least a minute.
  - With that policy and a silent Chromium microphone, the moment of a session's
    first text decided: 20 of 21 sessions answered one sent 5 s after the media
    connected, and 1 of 42 one sent at another moment within 10 s. Holding text
    back for a fixed time is therefore no remedy.
  - A reply can come late: in 32 server sessions, the first text, sent 5 s after
    the media connected, got its spoken reply 3 to 50 s later, with a median of
    26 s. In two sessions with wire timestamps, the server had written the text
    at once.
  - `session.commentary.append` instead, or an instruction to answer typed
    messages, did not help after a spoken turn.
- No passive context exists. The documentation calls `session.commentary.append`
  a task result or user text, and `session.thinking.append` needs the ID of a
  delegated task. OBSERVED: without instructions about it, the model stayed
  silent after most appends that state a fact, but answered one that asked a
  question and cut its current reply short in two sessions out of two. With the
  prefix `[context]` and an instruction not to reply to such text, 15 appends in
  three sessions caused neither, and the model recalled them. Two of them made
  the model answer user text it had ignored until then. One append of 12 KB was
  accepted and recalled.
- OBSERVED: speech over a reply stops it after about 2 s. No event reports it.
  `response.cancel` is unsupported.
- OBSERVED: with `delegation.type` `client`, the model hands large requests to a
  background worker (`session.delegation.created`), even with custom
  instructions, and stays silent after announcing it unless
  `session.commentary.append` with that `delegation_id` answers. An `error`
  answer kept it silent. `content` that says to answer by itself is not reliable:
  the model did so in six of seven sessions that sent it first, and in eight of
  20 where a client's own text for the task came first.
  Omitting `delegation` is accepted, but the model then ignored five of six text
  messages.
- OBSERVED: a refused voice closes the WebSocket with status 1007. A refused
  `session.model` leaves it open.

## Qwen-Audio-Realtime and Qwen-Omni-Realtime

Probed with `qwen-audio-3.1-realtime-flash` and `qwen3.8-omni-flash-realtime`.
OBSERVED unless noted:

- `POST https://{host}/api/v1/webrtc/realtime?model={model}` with the API key and
  the offer as `application/sdp` returns the answer. It carries no session ID.
- No server control connection exists: configuration, tools and usage pass only
  through the client's data channel, so a server needs the client to relay it.
- The offer needs an `m=application` section, otherwise `400`
  `remote_sdp_failed`. The server opens `txt` and sends its events there;
  commands work on any channel, including a client channel labelled `txt`.
- Audio sent before `session.update` is answered with the default configuration.
- Tools and token usage work. Both models accept manual turns, though OMNI-RTC
  documents server turn detection only.
- The server generates ahead of playback: audio continued 12.6 s after a
  `response.cancel` sent 4 s into a reply. `output_audio_buffer.clear` is
  rejected. User speech does stop the audio.
- `response.done` arrives when playback ends, and
  `response.function_call_arguments.done` before it.
- Audio-Realtime closed an idle session after 180 s and Omni after 300 s.
- No resume.

## Client notes

OBSERVED: Pion never fires `OnOpen` for `oai-events`, because Alibaba does not
acknowledge the channel, though sending on it works. Pion's
`TrackRemote.ReadRTP` fails on the empty payload type 0 packets that Alibaba
interleaves with Opus. Chromium opened its channel, with the Audio model.

## Not found

- An official sample repository.
- The maximum size of instructions and of one append.
