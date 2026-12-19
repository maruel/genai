# Scoreboard

## Realtime

| Model                    | ➛In   | Out➛   | Tool | Cancel | Input transcript | Voices | Hz in/out          | Limits | Usage |
| ------------------------ | ----- | ------ | ---- | ------ | ---------------- | ------ | ------------------ | ------ | ----- |
| moss-live-1.1🥇           | 🎤💬  | 🎤     | ✅⏳ | ✅     | auto             | ❌     | 16k/24k (16k, 48k) | ❌     | ❌    |
| moss-live-1.1-2026-12-03 | ?     | ?      | ?    | ?      | ?                | ?      | ?                  | ?      | ?     |

<details>
<summary>‼️ Click here for the legend of columns and symbols</summary>

- ✅: Implemented and works great
- ❌: Not supported by genai. The provider may support it, but genai does not (yet). Please send a PR to add
  it!
- ?: Queued: not measured yet
- 💬: Text
- 🎤: Audio: process an audio file (e.g. MP3, WAV, Flac, Opus) as input, or generate audio
- Tool: A tool call and its result round trip
    - ⏳: Honored an async tool: the turn ended before the result, and the result started the answer
- Cancel: Cancels a running response
- Input transcript: Sends transcripts of the user's speech
    - auto: without a request
- Voices: Number of voices the session accepts: the provider's voice-listing catalog when a catalog voice spoke, otherwise the documented voices
- Hz in/out: Native input and output sample rates; other accepted output rates in parentheses
- Limits: Returns the rate limits, including the remaining quota
- Usage: Reports token usage, or billed duration for a realtime session
</details>

## Warnings

- MOSS only supports the MOSS-Live realtime voice API in this client.
- Each user can keep at most 3 MOSS-Live connections open, and each connection ends after 60 minutes.
