# MOSS (MOSI)

- **Model**: https://platform.moss.cn/en/docs/models/moss-live/
- **Realtime API reference**: https://platform.moss.cn/en/docs/reference/moss-live
- **Integration guide**: https://platform.moss.cn/en/docs/scenarios/moss-live
- **Error codes**: https://platform.moss.cn/en/docs/errors-and-limits/error-codes
- **Official SDK**: npm `@mossai/mosslive`. Its browser demo under `examples/browser-demo/` shows the
  event flow; the SDK itself only covers task delegation. Inspect it with `npm pack @mossai/mosslive`.

API key env var: `MOSS_API_KEY`.

## Implementation notes

- Only the MOSS-Live realtime WebSocket is implemented. `moss-live-1.0` maps to `moss-live-1.1` on the
  server.
- The session uses untagged binary frames: raw 16 kHz PCM16 up, PCM16 down after each
  `response.audio.context`. `media.mode` `tagged-v1` is only needed for video and screen audio.
- Server playback mode acknowledges playback chunks, so the session never sends `playback.*` events.
- Tool results follow the documented flow: `conversation.item.create`, wait for
  `conversation.item.created`, then `response.create` with `call_ids`. `Receive` writes that request.
- Observed live: a run that calls a tool continues under the same `run_id` after the results and ends
  with a single `response.ended`. `response_id` and `response.id` in tool events equal the `run_id`.
- Observed live: after `response.cancel` the server sends `response.audio.stop` and
  `response.interrupted` but no `response.ended`; `response.interrupted` ends the turn.
- `GET /v1/audio/voices` lists voice IDs, mostly user-cloned community voices, so the scoreboard lists
  none.
- The session does not implement video, persona, scenario presets, standby (`idle_timeout_s`,
  `wake_policy`), `reply_language`, memory scopes, delegation, async tools or image content parts.
- Recordings: `RECORD=failure_only go test ./providers/moss -run TestClient/Scoreboard`. Qualifying an
  untested model with `-update-scoreboard` opens an extra probe session, so re-record without the flag
  afterwards.
