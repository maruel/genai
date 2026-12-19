# Scoreboard

## Intl

### Realtime

| Model                         | ➛In   | Out➛   | Tool | Cancel | Input transcript | Voices | Hz in/out | Limits | Usage |
| ----------------------------- | ----- | ------ | ---- | ------ | ---------------- | ------ | --------- | ------ | ----- |
| qwen-audio-3.1-realtime-flash | 🎤💬  | 🎤💬   | ✅   | ✅     | auto             | 1      | 16k/24k   | ❌     | ✅    |

<details>
<summary>‼️ Click here for the legend of columns and symbols</summary>

- ✅: Implemented and works great
- ❌: Not supported by genai. The provider may support it, but genai does not (yet). Please send a PR to add
  it!
- 💬: Text
- 🎤: Audio: process an audio file (e.g. MP3, WAV, Flac, Opus) as input, or generate audio
- Tool: A tool call and its result round trip
- Cancel: Cancels a running response
- Input transcript: Sends transcripts of the user's speech
    - auto: without a request
- Voices: Number of voices the session accepts: the provider's voice-listing catalog when a catalog voice spoke, otherwise the documented voices
- Hz in/out: Native input and output sample rates; other accepted output rates in parentheses
- Limits: Returns the rate limits, including the remaining quota
- Usage: Reports token usage, or billed duration for a realtime session
</details>

### Chat, embedding and decision

| Model                                           | Mode    | ➛In   | Out➛   | Tool     | JSON | Batch | File | Cite | Text | Probs | Limits | Usage | Finish |
| ----------------------------------------------- | ------- | ----- | ------ | -------- | ---- | ----- | ---- | ---- | ---- | ----- | ------ | ----- | ------ |
| qwen4-max🥇                                      | Sync🧠   | 💬📸  | 💬     | ✅🪨🕸️🔀 | ☁️   | ❌    | ❌   | ❌   | 🌱🛑  | ✅    | ❌     | ✅    | ✅     |
| qwen4-max🥇                                      | Stream🧠 | 💬📸  | 💬     | ✅🪨🕸️🔀 | ☁️   | ❌    | ❌   | ❌   | 🌱🛑  | ✅    | ❌     | ❌    | ❌     |
| qwen3-vl-plus                                   | Sync    | 💬📸  | 💬     | ✅🪨🔀   | ☁️   | ❌    | ❌   | ❌   | 🌱📏🛑 | ✅    | ❌     | ✅    | ✅     |
| qwen3-vl-plus                                   | Stream  | 💬📸  | 💬     | ✅🪨🔀   | ☁️   | ❌    | ❌   | ❌   | 🌱📏🛑 | ✅    | ❌     | ❌    | ❌     |
| qwen3.8-flash                                   | Sync🧠   | 💬📸  | 💬     | ✅🪨🕸️🔀 | ☁️   | ❌    | ❌   | ❌   | 🌱📏🛑 | ✅    | ❌     | ✅    | ✅     |
| qwen3.8-flash                                   | Stream🧠 | 💬📸  | 💬     | ✅🪨🕸️🔀 | ☁️   | ❌    | ❌   | ❌   | 🌱📏🛑 | ✅    | ❌     | ❌    | ❌     |
| qwen3.8-flash                                   | Sync    | 💬📸  | 💬     | ✅🪨🕸️🔀 | ☁️   | ❌    | ❌   | ❌   | 🌱📏🛑 | ✅    | ❌     | ✅    | ✅     |
| qwen3.8-flash                                   | Stream  | 💬📸  | 💬     | ✅🪨🕸️🔀 | ☁️   | ❌    | ❌   | ❌   | 🌱📏🛑 | ✅    | ❌     | ❌    | ❌     |
| qwen3.8-max                                     | Sync🧠   | 💬📸  | 💬     | ✅🪨🕸️🔀 | ☁️   | ❌    | ❌   | ❌   | 🌱📏🛑 | ✅    | ❌     | ✅    | ✅     |
| qwen3.8-max                                     | Stream🧠 | 💬📸  | 💬     | ✅🪨🕸️🔀 | ☁️   | ❌    | ❌   | ❌   | 🌱📏🛑 | ✅    | ❌     | ❌    | ❌     |
| ZHIPU/GLM-5.3                                   | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| ccai-pro                                        | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| decision-model                                  | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| deepseek-v3.2                                   | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| deepseek-v4-flash                               | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| deepseek-v4-flash-0731                          | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| deepseek-v4-pro                                 | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| deepseek-v4-pro-0813                            | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| deepseek-v4.1-flash                             | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| deepseek-v4.1-flash-1017                        | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| deepseek-v4.1-flash-1214                        | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| glm-5.1                                         | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| glm-5.2                                         | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| glm-5.2-fast-preview                            | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| glm-5.3                                         | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| glm-5.3-prime                                   | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| glm-5.4                                         | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| kimi-k2.6                                       | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| kimi-k2.7-code                                  | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| kimi-k3                                         | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| kimi/kimi-k3                                    | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mindlab/macaron-v1.1-venti-pro                  | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| pre-mock_new_gateway_session_affinity           | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| pre-qwen-mt-lite                                | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qvq-max                                         | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-audio-3.0-asr-flash                        | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-audio-3.1-realtime-plus                    | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-coder-plus                                 | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-flash                                      | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-flash-2025-07-28                           | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-flash-2025-07-28-us                        | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-flash-character                            | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-flash-us                                   | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-image-2.0                                  | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-image-2.0-2026-03-03                       | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-image-2.0-pro                              | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-image-2.0-pro-2026-03-03                   | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-image-2.0-pro-2026-04-22                   | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-image-2.0-pro-2026-06-22                   | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-image-3.0                                  | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-image-3.0-pro                              | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-image-edit                                 | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-image-edit-max                             | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-image-edit-max-2026-01-16                  | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-image-edit-plus                            | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-image-edit-plus-2025-10-30                 | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-image-edit-plus-2025-12-15                 | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-image-max                                  | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-image-max-2025-12-30                       | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-image-plus                                 | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-image-plus-2026-01-09                      | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-max                                        | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-max-2025-01-25                             | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-max-latest                                 | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-mt-flash                                   | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-mt-lite                                    | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-mt-plus                                    | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-mt-turbo                                   | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-omni-turbo                                 | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-plus                                       | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-plus-2025-01-25                            | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-plus-2025-04-28                            | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-plus-2025-07-14                            | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-plus-2025-07-28                            | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-plus-2025-09-11                            | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-plus-2025-12-01                            | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-plus-2025-12-01-us                         | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-plus-character                             | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-plus-latest                                | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-plus-us                                    | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-turbo                                      | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-turbo-2024-11-01                           | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-turbo-2025-04-28                           | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-turbo-latest                               | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-vl-max                                     | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-vl-max-2025-04-08                          | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-vl-max-2025-08-13                          | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-vl-max-latest                              | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-vl-ocr                                     | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-vl-ocr-2025-11-20                          | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-vl-plus                                    | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-vl-plus-2025-01-25                         | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-vl-plus-2025-05-07                         | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-vl-plus-latest                             | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen2-7b-instruct                               | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen2.5-14b-instruct                            | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen2.5-14b-instruct-1m                         | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen2.5-32b-instruct                            | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen2.5-72b-instruct                            | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen2.5-7b-instruct                             | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen2.5-7b-instruct-1m                          | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen2.5-vl-32b-instruct                         | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-0.6b                                      | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-1.7b                                      | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-14b                                       | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-235b-a22b                                 | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-235b-a22b-instruct-2507                   | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-235b-a22b-thinking-2507                   | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-30b-a3b                                   | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-30b-a3b-instruct-2507                     | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-30b-a3b-thinking-2507                     | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-32b                                       | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-4b                                        | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-8b                                        | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-asr-flash-2025-09-08-us                   | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-asr-flash-2026-02-10                      | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-asr-flash-realtime                        | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-asr-flash-realtime-2025-10-27             | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-asr-flash-realtime-2026-02-10             | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-asr-flash-us                              | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-coder-30b-a3b-instruct                    | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-coder-480b-a35b-instruct                  | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-coder-flash                               | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-coder-flash-2025-07-28                    | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-coder-next                                | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-coder-plus                                | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-coder-plus-2025-07-22                     | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-coder-plus-2025-09-23                     | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-livetranslate-flash                       | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-livetranslate-flash-2025-12-01            | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-livetranslate-flash-realtime              | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-livetranslate-flash-realtime-2025-09-22   | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-max                                       | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-max-2025-09-23                            | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-max-2026-01-23                            | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-max-preview                               | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-next-80b-a3b-instruct                     | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-next-80b-a3b-thinking                     | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-omni-30b-a3b-captioner                    | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-omni-flash                                | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-omni-flash-2025-09-15                     | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-omni-flash-2025-12-01                     | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-omni-flash-realtime                       | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-omni-flash-realtime-2025-09-15            | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-omni-flash-realtime-2025-12-01            | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-s2s-flash-realtime                        | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-tts-flash                                 | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-tts-flash-2025-09-18                      | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-tts-flash-2025-11-27                      | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-tts-flash-realtime                        | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-tts-flash-realtime-2025-09-18             | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-tts-flash-realtime-2025-11-27             | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-tts-instruct-flash                        | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-tts-instruct-flash-2026-01-26             | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-tts-instruct-flash-realtime               | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-tts-instruct-flash-realtime-2026-01-22    | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-tts-vc-2026-01-22                         | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-tts-vc-realtime-2025-11-27                | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-tts-vc-realtime-2026-01-15                | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-tts-vd-2026-01-26                         | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-tts-vd-realtime-2025-12-16                | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-tts-vd-realtime-2026-01-15                | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-235b-a22b-instruct                     | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-235b-a22b-thinking                     | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-30b-a3b-instruct                       | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-30b-a3b-thinking                       | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-32b-instruct                           | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-32b-thinking                           | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-8b-instruct                            | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-8b-thinking                            | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-flash-2025-10-15                       | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-flash-2025-10-15-us                    | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-flash-2026-01-22                       | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-flash-us                               | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-plus-2025-09-23                        | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-plus-2025-12-19                        | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.5-122b-a10b                               | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.5-27b                                     | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.5-35b-a3b                                 | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.5-397b-a17b                               | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.5-flash                                   | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.5-flash-2026-02-23                        | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.5-livetranslate-flash-realtime            | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.5-livetranslate-flash-realtime-2026-05-19 | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.5-omni-flash                              | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.5-omni-flash-2026-03-15                   | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.5-omni-flash-realtime                     | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.5-omni-flash-realtime-2026-03-15          | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.5-omni-plus                               | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.5-omni-plus-2026-03-15                    | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.5-omni-plus-realtime                      | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.5-omni-plus-realtime-2026-03-15           | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.5-plus                                    | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.5-plus-2026-02-15                         | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.5-plus-2026-04-20                         | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.6-27b                                     | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.6-35b-a3b                                 | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.6-flash                                   | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.6-flash-2026-04-16                        | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.6-max-preview                             | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.6-plus                                    | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.6-plus-2026-04-02                         | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.7-flash                                   | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.7-flash-2026-07-15                        | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.7-max                                     | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.7-max-2026-05-17                          | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.7-max-2026-05-20                          | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.7-max-2026-06-08                          | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.7-max-preview                             | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.7-plus                                    | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.7-plus-2026-05-26                         | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.7-text-embedding                          | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.8-2.4t-a95b                               | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.8-27b                                     | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.8-livetranslate-flash-realtime            | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.8-max-0902                                | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.8-omni-flash                              | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.8-omni-flash-realtime                     | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen4-35b-a3b                                   | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwq-plus                                        | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwq-plus-2025-03-05                             | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| text-embedding-v3                               | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| text-embedding-v4                               | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| tongyi-tingwu-slp                               | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| wan2.6-image                                    | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| wan2.6-t2i                                      | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| wan2.7-image                                    | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| wan2.7-image-pro                                | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| z-image-turbo                                   | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |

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
- 📸: Image: process an image as input; most providers support PNG, JPG, WEBP and non-animated GIF, or generate images
- Tool: Tool calling, using [genai.ToolDef](https://pkg.go.dev/github.com/maruel/genai#ToolDef); best is ✅🪨🕸️🔀
    - 🪨: Tool calling can be forced; aka you can force the model to call a tool. This is great.
    - 🕸️: Web search
    - 🔀: Supports messages and tool calls out of order
- JSON: ability to output JSON in free form, or with a forced schema specified as a Go struct
    - ✅: Supports both free form and with a schema
    - ☁️ :Supports only free form
- Batch: Process asynchronously batches during off peak hours at a discounts
- Text: Text features
    - '🌱': Seed option for deterministic output
    - '📏': MaxTokens option to cap the amount of returned tokens
    - '🛑': Stop sequence to stop generation when a token is generated
- File: Upload and store large files via a separate API
- Cite: Citation generation from a provided document, specially useful for RAG
- Probs: Return logprobs to analyse each token probabilities
- Limits: Returns the rate limits, including the remaining quota
- Usage: Reports token usage, or billed duration for a realtime session
</details>

## US

| Model                          | Mode    | ➛In   | Out➛   | Tool     | JSON | Batch | File | Cite | Text | Probs | Limits | Usage | Finish |
| ------------------------------ | ------- | ----- | ------ | -------- | ---- | ----- | ---- | ---- | ---- | ----- | ------ | ----- | ------ |
| qwen4-max🥇                     | Sync🧠   | 💬📸  | 💬     | ✅🪨🕸️🔀 | ☁️   | ❌    | ❌   | ❌   | 🌱🛑  | ✅    | ❌     | ✅    | ✅     |
| qwen4-max🥇                     | Stream🧠 | 💬📸  | 💬     | ✅🪨🕸️🔀 | ☁️   | ❌    | ❌   | ❌   | 🌱🛑  | ✅    | ❌     | ❌    | ❌     |
| qwen3-vl-plus                  | Sync    | 💬📸  | 💬     | ✅🪨🔀   | ☁️   | ❌    | ❌   | ❌   | 🌱📏🛑 | ✅    | ❌     | ✅    | ✅     |
| qwen3-vl-plus                  | Stream  | 💬📸  | 💬     | ✅🪨🔀   | ☁️   | ❌    | ❌   | ❌   | 🌱📏🛑 | ✅    | ❌     | ❌    | ❌     |
| qwen3.8-flash                  | Sync🧠   | 💬📸  | 💬     | 💨🪨🕸️   | ☁️   | ❌    | ❌   | ❌   | 🌱📏🛑 | ✅    | ❌     | ✅    | ✅     |
| qwen3.8-flash                  | Stream🧠 | 💬📸  | 💬     | ✅🪨🕸️🔀 | ☁️   | ❌    | ❌   | ❌   | 🌱📏🛑 | ✅    | ❌     | ❌    | ❌     |
| qwen3.8-flash                  | Sync    | 💬📸  | 💬     | ✅🪨🕸️🔀 | ☁️   | ❌    | ❌   | ❌   | 🌱📏🛑 | ✅    | ❌     | ✅    | ✅     |
| qwen3.8-flash                  | Stream  | 💬📸  | 💬     | ✅🪨🕸️🔀 | ☁️   | ❌    | ❌   | ❌   | 🌱📏🛑 | ✅    | ❌     | ❌    | ❌     |
| qwen3.8-max                    | Sync🧠   | 💬📸  | 💬     | ✅🪨🕸️🔀 | ☁️   | ❌    | ❌   | ❌   | 🌱📏🛑 | ✅    | ❌     | ✅    | ✅     |
| qwen3.8-max                    | Stream🧠 | 💬📸  | 💬     | 💨🪨🕸️   | ☁️   | ❌    | ❌   | ❌   | 🌱📏🛑 | ✅    | ❌     | ❌    | ❌     |
| deepseek-v4-flash              | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| deepseek-v4-flash-0731         | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| deepseek-v4-flash-0731-us      | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| deepseek-v4-flash-us           | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| deepseek-v4-pro                | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| deepseek-v4-pro-0813           | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| deepseek-v4-pro-0813-us        | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| deepseek-v4-pro-us             | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| deepseek-v4.1-flash            | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| deepseek-v4.1-flash-1017       | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| glm-5.1                        | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| glm-5.2                        | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| glm-5.2-us                     | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| glm-5.3                        | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| kimi-k2.5                      | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| kimi-k2.7-code                 | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| kimi-k3                        | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| kimi-k3.1-pro                  | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| pre-qwen-mt-lite               | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| pre-zhongyun-test-chat         | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-flash                     | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-flash-2025-07-28          | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-flash-2025-07-28-us       | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-flash-character           | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-flash-us                  | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-image-3.0                 | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-image-3.0-pro             | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-mt-flash                  | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-mt-lite                   | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-mt-plus                   | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-plus                      | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-plus-2025-07-28           | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-plus-2025-09-11           | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-plus-2025-12-01           | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-plus-2025-12-01-us        | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-plus-character            | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-plus-us                   | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-vl-ocr                    | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen-vl-ocr-2025-11-20         | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-14b                      | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-235b-a22b                | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-235b-a22b-instruct-2507  | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-235b-a22b-thinking-2507  | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-30b-a3b                  | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-30b-a3b-instruct-2507    | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-30b-a3b-thinking-2507    | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-32b                      | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-8b                       | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-asr-flash-2025-09-08-us  | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-asr-flash-us             | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-coder-30b-a3b-instruct   | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-coder-480b-a35b-instruct | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-coder-flash              | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-coder-flash-2025-07-28   | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-coder-plus               | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-coder-plus-2025-07-22    | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-coder-plus-2025-09-23    | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-max                      | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-max-2025-09-23           | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-max-preview              | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-next-80b-a3b-instruct    | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-next-80b-a3b-thinking    | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-235b-a22b-instruct    | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-235b-a22b-thinking    | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-30b-a3b-instruct      | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-30b-a3b-thinking      | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-32b-instruct          | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-32b-thinking          | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-8b-instruct           | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-8b-thinking           | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-flash-2025-10-15      | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-flash-2025-10-15-us   | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-flash-2026-01-22      | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-flash-2026-01-22-us   | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-flash-us              | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-plus-2025-09-23       | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-plus-2025-12-19       | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-plus-2025-12-19-us    | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3-vl-plus-us               | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.5-122b-a10b              | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.5-27b                    | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.5-35b-a3b                | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.5-397b-a17b              | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.5-flash                  | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.5-flash-2026-02-23       | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.5-plus                   | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.6-35b-a3b                | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.6-flash                  | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.6-flash-2026-04-16       | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.6-flash-us               | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.6-plus-2026-04-02        | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.7-flash                  | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.7-flash-2026-07-15       | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.7-max                    | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.7-max-2026-05-20         | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.7-max-2026-06-08         | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.7-max-us                 | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.7-plus                   | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.7-plus-2026-05-26        | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.7-plus-us                | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.8-max-0902               | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| qwen3.8-omni-flash             | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| wan2.6-image                   | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| wan2.6-t2i                     | ?       | ?     | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |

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
- 📸: Image: process an image as input; most providers support PNG, JPG, WEBP and non-animated GIF, or generate images
- 💨: Feature is flaky (Tool calling) or inconsistent (Usage or Finish reason is not always reported)
- Tool: Tool calling, using [genai.ToolDef](https://pkg.go.dev/github.com/maruel/genai#ToolDef); best is ✅🪨🕸️🔀
    - 🪨: Tool calling can be forced; aka you can force the model to call a tool. This is great.
    - 🕸️: Web search
    - 🔀: Supports messages and tool calls out of order
- JSON: ability to output JSON in free form, or with a forced schema specified as a Go struct
    - ✅: Supports both free form and with a schema
    - ☁️ :Supports only free form
- Batch: Process asynchronously batches during off peak hours at a discounts
- Text: Text features
    - '🌱': Seed option for deterministic output
    - '📏': MaxTokens option to cap the amount of returned tokens
    - '🛑': Stop sequence to stop generation when a token is generated
- File: Upload and store large files via a separate API
- Cite: Citation generation from a provided document, specially useful for RAG
- Probs: Return logprobs to analyse each token probabilities
- Limits: Returns the rate limits, including the remaining quota
- Usage: Reports token usage, or billed duration for a realtime session
</details>
