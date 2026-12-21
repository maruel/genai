# MOSS (MOSI)

- **Model**: https://platform.moss.cn/en/docs/models/moss-live/
- **Realtime API reference**: https://platform.moss.cn/en/docs/reference/moss-live
- **Integration guide**: https://platform.moss.cn/en/docs/scenarios/moss-live
- **Error codes**: https://platform.moss.cn/en/docs/errors-and-limits/error-codes
- **Official SDK**: npm `@mossai/mosslive`. Its browser demo under `examples/browser-demo/` shows the
  event flow; the SDK covers task delegation and WebRTC playback. Inspect it with
  `npm pack @mossai/mosslive`.

API key env var: `MOSS_API_KEY`.

## Implementation notes

- Only the MOSS-Live realtime conversation is implemented, over a WebSocket or for a WebRTC client. Read
  [docs/WEBRTC.md](docs/WEBRTC.md) before changing `realtime_peer.go` or `playback.go`.
- `moss-live-1.0` maps to `moss-live-1.1` on the server.
- The WebSocket session uses untagged binary frames: raw 16 kHz PCM16 up, PCM16 down after each
  `response.audio.context`. `media.mode` `tagged-v1` is only needed for video and screen audio.
- Server playback mode acknowledges playback chunks, so the session never sends `playback.*` events.
- Tool results follow the documented flow: `conversation.item.create`, wait for
  `conversation.item.created`, then `response.create` with `call_ids`. `Receive` writes that request.
- Observed live: a run that calls a tool continues under the same `run_id` after the results and ends
  with a single `response.ended`. `response_id` and `response.id` in tool events equal the `run_id`.
- Observed live: after `response.cancel` the server sends `response.audio.stop` and
  `response.interrupted` but no `response.ended`; `response.interrupted` ends the turn.
- Async tools, `moss-live-1.1-2026-12-03`, 2026-12-15 and 2026-12-16. The session declares `Async`
  tools `async_query` when `ReadOnly` and `async_effect` otherwise; it does not send
  `session.tool_task.*`.
  - Observed live: an async `response.function_call_arguments.done` carries `execution_mode`, `task_id`
    (`<run_id>.call_<hex>`), `revision` and `arguments_sha256`, and has no `type`. Its `call_id` is a UUID
    and its `response_id` is a run ID that no other event carries. No `response.done` follows.
  - Observed live: the model says the task is queued, then ends the turn with `response.ended` before
    the result.
  - Observed live: `function_call_output` alone gets `conversation.item.created` and no reply, whether it
    arrives before or after `response.ended`. `response.create` with `call_ids` starts a new `run_id`
    (`response.created` to `response.ended`) under the `turn_id` that called the tool, even after a later
    turn.
  - Observed live: `session.tool_task.updated` arrives only in reply to `session.tool_task.revise` or
    `session.tool_task.cancel`, never on dispatch or result. States seen: `queued` (revise), `cancelled`.
  - Observed live: `revise` needs `arguments` as a JSON object; a string gets `invalid_public_request`.
    A revise sends `updated` (`revision` 2, `queued`), `cancel_requested` for revision 1, then
    `function_call_arguments.done` with a new `call_id` and `revision` 2. A revise with a stale
    `expected_revision` gets `tool_task_conflict`.
  - Observed live: `cancel` sends `updated` (`revision` 2, `cancelled`) and `cancel_requested` for
    revision 1. A second `cancel` with the stale `expected_revision` 1 gets the same `updated`, not
    `tool_task_conflict`. An unknown `task_id` gets `unknown_tool_task`.
  - Observed live: `cancel_requested.reason` is always `cancelled_or_superseded_or_timeout`, so it does
    not tell a revision from a cancellation.
  - Observed live: a result for a cancelled or superseded `call_id` gets `error` `invalid_tool_result`
    without `client_event_id` and creates no item.
  - Observed live: a spoken correction or "never mind, cancel that" did not make the model revise or
    cancel; it claimed it had, and later narrated the late result. After a client revise to Paris, it read
    the Paris result as London.
  - Observed live 2026-12-16: the model called an argument-free `async_effect` `open_garage` tool when
    the session instructions said "When the user asks to open the garage, call open_garage and tell them
    it is opening" and the text turn said "Open the garage. Call open_garage". The call and the late
    result follow the `async_query` flow above: same fields, `revision` 1, "The garage is opening now"
    then `response.ended` before the result, and `response.create` with `call_ids` starts a new run
    under the calling `turn_id`. Omitting `read_only` is accepted.
  - Observed live 2026-12-16: a `send_message` tool with `to` and `body`, declared `async_effect`, was
    called in 1 of 3 logged probe sessions and in none of 3 recording attempts; declared sync, it was
    called in neither of 2 logged sessions with the same wording. Otherwise the model said the message
    was sent. Phrasings tried: "you must call send_message ... never claim a message was sent unless
    you called it", and "call send_message and tell them it is being sent", with and without an
    explicit `"read_only": false`. Four sessions on 2026-12-15 never called an `async_effect` tool.
    The call rate depends on the task more than on the execution mode.
  - Observed live: a `response.create` sent while a turn speaks starts after that turn's `response.ended`.
  - Observed live: a text turn sent with the generic `response.create` instructions got a Chinese "let
    me check" and no call; session instructions that name the tool made the model call it.
  - Not observed: timeout (needs 120 s per session).
- `GET /v1/audio/voices` lists voice IDs, mostly user-cloned community voices, so the scoreboard lists
  none.
- `RealtimeOptionAudio.OutputLanguage` sends its primary language as `reply_language` in the setup
  `session.update`; a language outside `ReplyLanguage` is `ErrNotSupported`. The API has no input or
  transcription language setting, so the session rejects `RealtimeOptionAudio.InputLanguage`.
- Observed live 2026-12-17: under "Follow the user's request exactly.", the text turn "Say hello. Use only
  one word." got "你好" without `reply_language` (5 of 5) and "Hello." with `en` (5 of 5). With `fr`, "What
  is the capital of Italy?" got "La capitale de l'Italie est Rome.": the setting forces the reply language.
- The session does not implement video, persona, scenario presets, standby (`idle_timeout_s`,
  `wake_policy`), memory scopes, delegation, task revise or cancel, or image content parts.
- Recordings: `RECORD=failure_only go test ./providers/moss -run TestClient/Scoreboard`. Qualifying an
  untested model with `-update-scoreboard` opens an extra probe session, so re-record without the flag
  afterwards. `TestClient/BackgroundTool` records one `async_query` and one `async_effect` call with
  their late results.
