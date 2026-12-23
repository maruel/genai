# Scoreboard

## Realtime

| Model                 | ➛In    | Out➛   | Tool | Cancel | Input transcript | Voices | Hz in/out     | Limits | Usage |
| --------------------- | ------ | ------ | ---- | ------ | ---------------- | ------ | ------------- | ------ | ----- |
| gpt-live-1.2          | 🎤💬   | 🎤     | ✅   | ❌     | auto             | 10     | 24k/24k (16k) | ❌     | ✅    |
| gpt-realtime-2.1🧠     | 🎤💬📸 | 🎤💬   | ✅   | ✅     | on request💲      | 10     | 24k/24k       | ✅     | ✅    |
| gpt-realtime-2.1      | 🎤💬📸 | 🎤💬   | ✅   | ✅     | on request💲      | 10     | 24k/24k       | ✅     | ✅    |
| gpt-realtime-2.1-mini | 🎤💬📸 | 🎤💬   | ✅   | ✅     | on request💲      | 10     | 24k/24k       | ✅     | ✅    |

<details>
<summary>‼️ Click here for the legend of columns and symbols</summary>

- 🧠 after the model: the thinking-mode row
- ✅: Implemented and works great
- ❌: Not supported by genai. The provider may support it, but genai does not (yet). Please send a PR to add
  it!
- 💬: Text
- 📸: Image: process an image as input; most providers support PNG, JPG, WEBP and non-animated GIF, or generate images
- 🎤: Audio: process an audio file (e.g. MP3, WAV, Flac, Opus) as input, or generate audio
- Tool: A tool call and its result round trip
- Cancel: Cancels a running response
- Input transcript: Sends transcripts of the user's speech
    - auto: without a request
    - on request: only with RealtimeOptionAudio.InputTranscription
    - 💲: a separate transcription model reports its own usage
- Voices: Number of voices the session accepts: the provider's voice-listing catalog when a catalog voice spoke, otherwise the documented voices
- Hz in/out: Native input and output sample rates; other accepted output rates in parentheses
- Limits: Returns the rate limits, including the remaining quota
- Usage: Reports token usage, or billed duration for a realtime session
    - 💲: Also reports monetary cost
</details>

## Transcription

| Model               | ➛In   | Out➛   | Drafts | Input language | Hz in | Limits | Usage |
| ------------------- | ----- | ------ | ------ | -------------- | ----- | ------ | ----- |
| gpt-live-transcribe | 🎤    | 💬     | ✅     | hint           | 24k   | ❌     | ❌    |

<details>
<summary>‼️ Click here for the legend of columns and symbols</summary>

- ✅: Implemented and works great
- ❌: Not supported by genai. The provider may support it, but genai does not (yet). Please send a PR to add
  it!
- 💬: Text
- 🎤: Audio: process an audio file (e.g. MP3, WAV, Flac, Opus) as input, or generate audio
- Drafts: Sends transcripts before the final one
- Input language: Accepts RealtimeOptionAudio.InputLanguage
    - hint: the language guides recognition
- Hz in: Native input sample rate
- Limits: Returns the rate limits, including the remaining quota
- Usage: Reports token usage, or billed duration for a realtime session
</details>

## Chat, embedding and decision

| Model                                   | Mode      | ➛In    | Out➛   | Tool   | JSON | Batch | File | Cite | Text | Probs | Limits | Usage | Finish |
| --------------------------------------- | --------- | ------ | ------ | ------ | ---- | ----- | ---- | ---- | ---- | ----- | ------ | ----- | ------ |
| gpt-6.3-astra🥇                          | Sync🧠     | 💬📄📸 | 💬     | ✅🪨🕸️ | ✅   | ✅    | ❌   | ❌   | ❌   | ❌    | ✅     | ✅    | ✅     |
| gpt-6.3-astra🥇                          | Stream🧠   | 💬📄📸 | 💬     | ✅🪨🕸️ | ✅   | ✅    | ❌   | ❌   | ❌   | ❌    | ✅     | ✅    | ✅     |
| gpt-6.1-terra🥈                          | Sync🧠     | 💬📄📸 | 💬     | ✅🪨🕸️ | ✅   | ✅    | ❌   | ❌   | ❌   | ❌    | ✅     | ✅    | ✅     |
| gpt-6.1-terra🥈                          | Stream🧠   | 💬📄📸 | 💬     | ✅🪨🕸️ | ✅   | ✅    | ❌   | ❌   | ❌   | ❌    | ✅     | ✅    | ✅     |
| gpt-image-2.6-sunburst🥇🥈                | Sync      | 💬     | 📸     | ❌     | ❌   | ✅    | ❌   | ❌   | ❌   | ❌    | ❌     | ✅    | ❌     |
| gpt-6-luna🥉                             | Sync🧠     | 💬📄📸 | 💬     | ✅🪨🕸️ | ✅   | ✅    | ❌   | ❌   | ❌   | ❌    | ✅     | ✅    | ✅     |
| gpt-6-luna🥉                             | Stream🧠   | 💬📄📸 | 💬     | ✅🪨🕸️ | ✅   | ✅    | ❌   | ❌   | ❌   | ❌    | ✅     | ✅    | ✅     |
| gpt-6-luna🥇🥈🥉                           | SystemOne | 💬📸   | 🎯      | ❌     | ❌   | ❌    | ❌   | ❌   | ❌   | ❌    | ❌     | ✅    | ❌     |
| gpt-image-2.6-flare🥉                    | Sync      | 💬     | 📸     | ❌     | ❌   | ✅    | ❌   | ❌   | ❌   | ❌    | ❌     | ✅    | ❌     |
| gpt-6-luna                              | Sync🧠WS   | 💬📄📸 | 💬     | ✅🪨🕸️ | ✅   | ✅    | ❌   | ❌   | ❌   | ❌    | ❌     | ✅    | ✅     |
| gpt-6-luna                              | Stream🧠WS | 💬📄📸 | 💬     | ✅🪨🕸️ | ✅   | ✅    | ❌   | ❌   | ❌   | ❌    | ❌     | ✅    | ✅     |
| gpt-6.1-sol                             | Sync🧠     | 💬📄📸 | 💬     | ✅🪨🕸️ | ✅   | ✅    | ❌   | ❌   | ❌   | ❌    | ✅     | ✅    | ✅     |
| gpt-6.1-sol                             | Stream🧠   | 💬📄📸 | 💬     | ✅🪨🕸️ | ✅   | ✅    | ❌   | ❌   | ❌   | ❌    | ✅     | ✅    | ✅     |
| gpt-image-1-mini                        | Sync      | 💬     | 📸     | ❌     | ❌   | ✅    | ❌   | ❌   | ❌   | ❌    | ❌     | ✅    | ❌     |
| gpt-image-2.5-sunburst                  | Sync      | 💬     | 📸     | ❌     | ❌   | ✅    | ❌   | ❌   | ❌   | ❌    | ❌     | ✅    | ❌     |
| text-embedding-3-small                  | Embed     | 💬     | 🧬      | ❌     | ❌   | ❌    | ❌   | ❌   | ❌   | ❌    | ❌     | ✅    | ❌     |
| babbage-002                             | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| chat-latest                             | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| chatgpt-image-latest                    | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| dall-e-2                                | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| dall-e-3                                | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| davinci-002                             | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-3.5-turbo                           | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-3.5-turbo-0125                      | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-3.5-turbo-1106                      | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-3.5-turbo-16k                       | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-3.5-turbo-instruct                  | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-3.5-turbo-instruct-0914             | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4                                   | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4-0613                              | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4-turbo                             | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4-turbo-2024-04-09                  | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4.1                                 | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4.1-2025-04-14                      | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4.1-mini                            | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4.1-mini-2025-04-14                 | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4.1-nano                            | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4.1-nano-2025-04-14                 | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4o                                  | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4o-2024-05-13                       | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4o-2024-08-06                       | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4o-2024-11-20                       | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4o-audio-preview                    | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4o-audio-preview-2024-12-17         | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4o-audio-preview-2025-06-03         | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4o-mini                             | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4o-mini-2024-07-18                  | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4o-mini-audio-preview               | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4o-mini-audio-preview-2024-12-17    | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4o-mini-realtime-preview            | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4o-mini-realtime-preview-2024-12-17 | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4o-mini-search-preview              | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4o-mini-search-preview-2025-03-11   | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4o-mini-transcribe                  | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4o-mini-transcribe-2025-03-20       | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4o-mini-transcribe-2025-12-15       | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4o-mini-tts                         | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4o-mini-tts-2025-03-20              | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4o-mini-tts-2025-12-15              | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4o-realtime-preview                 | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4o-realtime-preview-2024-12-17      | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4o-realtime-preview-2025-06-03      | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4o-search-preview                   | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4o-search-preview-2025-03-11        | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4o-transcribe                       | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-4o-transcribe-diarize               | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5                                   | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5-2025-08-07                        | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5-chat-latest                       | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5-codex                             | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5-mini                              | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5-mini-2025-08-07                   | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5-nano                              | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5-nano-2025-08-07                   | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5-pro                               | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5-pro-2025-10-06                    | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5-search-api                        | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5-search-api-2025-10-14             | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5.1                                 | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5.1-2025-11-13                      | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5.1-chat-latest                     | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5.1-codex                           | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5.1-codex-max                       | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5.1-codex-mini                      | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5.2                                 | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5.2-2025-12-11                      | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5.2-chat-latest                     | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5.2-codex                           | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5.2-pro                             | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5.2-pro-2025-12-11                  | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5.3-chat-latest                     | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5.3-codex                           | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5.4                                 | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5.4-2026-03-05                      | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5.4-mini                            | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5.4-mini-2026-03-17                 | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5.4-nano                            | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5.4-nano-2026-03-17                 | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5.4-pro                             | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5.4-pro-2026-03-05                  | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5.5                                 | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5.5-2026-04-23                      | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5.5-pro                             | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5.5-pro-2026-04-23                  | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5.6-luna                            | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5.6-sol                             | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-5.6-terra                           | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-6-astra                             | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-6-astra-healthcare                  | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-6-luna-healthcare                   | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-6-sol                               | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-6.1-sol-healthcare                  | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-6.1-terra-healthcare                | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-6.2-astra                           | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-6.2-astra-healthcare                | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-6.2-sol                             | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-6.2-sol-healthcare                  | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-6.3-astra-healthcare                | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-audio                               | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-audio-1.5                           | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-audio-2025-08-28                    | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-audio-mini                          | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-audio-mini-2025-10-06               | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-audio-mini-2025-12-15               | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-image-1                             | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-image-1.5                           | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-image-2                             | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-image-2-2026-04-21                  | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-image-2.5-flare                     | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-image-2.5-flare-2026-09-08          | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-image-2.5-sunburst-2026-09-08       | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-live-1                              | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-live-1.1                            | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-realtime                            | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-realtime-1.5                        | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-realtime-2                          | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-realtime-2025-08-28                 | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-realtime-mini                       | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-realtime-mini-2025-10-06            | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-realtime-mini-2025-12-15            | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-realtime-translate                  | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-realtime-whisper                    | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gpt-transcribe                          | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| o1                                      | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| o1-2024-12-17                           | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| o1-pro                                  | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| o1-pro-2025-03-19                       | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| o3                                      | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| o3-2025-04-16                           | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| o3-deep-research                        | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| o3-deep-research-2025-06-26             | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| o3-mini                                 | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| o3-mini-2025-01-31                      | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| o3-pro                                  | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| o3-pro-2025-06-10                       | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| o4-mini                                 | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| o4-mini-2025-04-16                      | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| o4-mini-deep-research                   | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| o4-mini-deep-research-2025-06-26        | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| omni-moderation-2024-09-26              | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| omni-moderation-latest                  | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| sora-2                                  | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| sora-2-pro                              | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| text-embedding-3-large                  | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| text-embedding-ada-002                  | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| tts-1                                   | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| tts-1-1106                              | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| tts-1-hd                                | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| tts-1-hd-1106                           | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| whisper-1                               | ?         | ?      | ?      | ?      | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |

<details>
<summary>‼️ Click here for the legend of columns and symbols</summary>

- Sync:   Runs synchronously, the reply is only returned once completely generated
- Stream: Streams the reply as it is generated. Occasionally less features are supported in this mode
- 🧠: Has chain-of-thought thinking process
    - Both redacted (Anthropic, Gemini, OpenAI) and explicit (Deepseek R1, Qwen3, etc)
    - Many models can be used in both mode. In this case they will have two rows, one with thinking and one
      without. It is frequent that certain functionalities are limited in thinking mode, like tool calling.
- ✅: Implemented and works great
- ❌: Not supported by genai. The provider may support it, but genai does not (yet). Please send a PR to add
  it!
- ?: Queued: not measured yet
- 💬: Text
- 🎯: Decision: typed answers returned by SystemOne
- 🧬: Embedding: text vectors with qualified input order and semantic retrieval
- WS: Measured over the WebSocket wire instead of HTTP.
- 📄: PDF: process a PDF as input, possibly with OCR
- 📸: Image: process an image as input; most providers support PNG, JPG, WEBP and non-animated GIF, or generate images
- Tool: Tool calling, using [genai.ToolDef](https://pkg.go.dev/github.com/maruel/genai#ToolDef); best is ✅🪨🕸️🔀
    - 🪨: Tool calling can be forced; aka you can force the model to call a tool. This is great.
    - 🕸️: Web search
- JSON: ability to output JSON in free form, or with a forced schema specified as a Go struct
    - ✅: Supports both free form and with a schema
- Batch: Process asynchronously batches during off peak hours at a discounts
- Text: Text features
- File: Upload and store large files via a separate API
- Cite: Citation generation from a provided document, specially useful for RAG
- Probs: Return logprobs to analyse each token probabilities
- Limits: Returns the rate limits, including the remaining quota
- Usage: Reports token usage, or billed duration for a realtime session
</details>

## Warnings

- OpenAI API supports more than what the client currently supports.
- Tool calling works very well but is biased; the model is lazy and when it's unsure, it will use the tool's first argument.
- Rate limit is based on how much you spend per month: https://platform.openai.com/docs/guides/rate-limits
