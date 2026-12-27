# Scoreboard

## Transcription

| Model                              | ➛In   | Out➛   | Drafts | Input language | Hz in | Limits | Usage |
| ---------------------------------- | ----- | ------ | ------ | -------------- | ----- | ------ | ----- |
| voxtral-mini-transcribe-realtime-3 | 🎤    | 💬     | ✅     | hint           | 16k   | ❌     | ❌    |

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

| Model                                 | Mode    | ➛In      | Out➛   | Tool | JSON | Batch | File | Cite | Text | Probs | Limits | Usage | Finish |
| ------------------------------------- | ------- | -------- | ------ | ---- | ---- | ----- | ---- | ---- | ---- | ----- | ------ | ----- | ------ |
| mistral-large-4-0🥇                    | Sync🧠   | 🎤💬📄📸 | 💬     | ✅🪨 | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ❌    | ✅     | ✅    | ✅     |
| mistral-large-4-0🥇                    | Stream🧠 | 🎤💬📄📸 | 💬     | ✅🪨 | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ❌    | ✅     | ✅    | ✅     |
| mistral-medium-latest🥈                | Sync    | 💬📄📸   | 💬     | ✅🪨 | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ❌    | ✅     | ✅    | ✅     |
| mistral-medium-latest🥈                | Stream  | 💬📄📸   | 💬     | ✅🪨 | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ❌    | ❌     | ✅    | ✅     |
| mistral-small-latest🥉                 | Sync    | 💬📄📸   | 💬     | ✅🪨 | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ❌    | ✅     | ✅    | ✅     |
| mistral-small-latest🥉                 | Stream  | 💬📄📸   | 💬     | ✅🪨 | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ❌    | ❌     | ✅    | ✅     |
| ministral-14b-2512                    | Sync    | 💬📄📸   | 💬     | ✅🪨 | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ❌    | ✅     | ✅    | ✅     |
| ministral-14b-2512                    | Stream  | 💬📄📸   | 💬     | ✅🪨 | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ❌    | ❌     | ✅    | ✅     |
| ministral-14b-latest                  | Sync    | 💬📄📸   | 💬     | ✅🪨 | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ❌    | ✅     | ✅    | ✅     |
| ministral-14b-latest                  | Stream  | 💬📄📸   | 💬     | ✅🪨 | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ❌    | ❌     | ✅    | ✅     |
| ministral-3b-2512                     | Sync    | 💬📸     | 💬     | ✅🪨 | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ❌    | ✅     | ✅    | ✅     |
| ministral-3b-2512                     | Stream  | 💬📸     | 💬     | ✅🪨 | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ❌    | ❌     | ✅    | ✅     |
| ministral-3b-latest                   | Sync    | 💬📸     | 💬     | ✅🪨 | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ❌    | ✅     | ✅    | ✅     |
| ministral-3b-latest                   | Stream  | 💬📸     | 💬     | ✅🪨 | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ❌    | ❌     | ✅    | ✅     |
| ministral-8b-2512                     | Sync    | 💬📄📸   | 💬     | ✅🪨 | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ❌    | ✅     | ✅    | ✅     |
| ministral-8b-2512                     | Stream  | 💬📄📸   | 💬     | ✅🪨 | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ❌    | ❌     | ✅    | ✅     |
| mistral-large-2512                    | Sync    | 💬📄📸   | 💬     | ✅🪨 | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ❌    | ✅     | ✅    | ✅     |
| mistral-large-2512                    | Stream  | 💬📄📸   | 💬     | ✅🪨 | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ❌    | ❌     | ✅    | ✅     |
| mistral-large-latest                  | Sync    | 💬📄📸   | 💬     | ✅🪨 | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ❌    | ✅     | ✅    | ✅     |
| mistral-large-latest                  | Stream  | 💬📄📸   | 💬     | ✅🪨 | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ❌    | ❌     | ✅    | ✅     |
| mistral-vibe-cli-latest               | Sync    | 💬📄     | 💬     | ✅🪨 | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ❌    | ✅     | ✅    | ✅     |
| mistral-vibe-cli-latest               | Stream  | 💬📄     | 💬     | ✅🪨 | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ❌    | ❌     | ✅    | ✅     |
| voxtral-small-latest                  | Sync    | 🎤💬     | 💬     | ✅🪨 | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ❌    | ✅     | ✅    | ✅     |
| voxtral-small-latest                  | Stream  | 🎤💬     | 💬     | ✅🪨 | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ❌    | ❌     | ✅    | ✅     |
| codestral-2411-rc5                    | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| codestral-2412                        | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| codestral-2501                        | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| codestral-2508                        | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| codestral-embed                       | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| codestral-embed-2505                  | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| codestral-latest                      | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| deepseek-v4-1-flash-1017              | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| devstral-2512                         | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| devstral-latest                       | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| devstral-medium-2507                  | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| devstral-medium-latest                | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| devstral-small-2507                   | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| devstral-small-latest                 | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| glm-5-2                               | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| glm-5-latest                          | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| glm-5-latest-short                    | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| labs-leanstral-1-5                    | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| labs-leanstral-1-5-1                  | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| labs-leanstral-2603                   | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| labs-mistral-small-creative           | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| magistral-medium-2509                 | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| magistral-medium-latest               | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| magistral-small-2509                  | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| magistral-small-latest                | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| ministral-3b-2410                     | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| ministral-8b-2410                     | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| ministral-8b-latest                   | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-5-0-flash                     | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-5-0-nano                      | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-5-flash                       | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-5-nano                        | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-code-agent-latest             | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-code-fim-latest               | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-code-latest                   | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-embed                         | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-embed-2312                    | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-large-2411                    | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-large-4                       | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-large-pixtral-2411            | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-medium                        | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-medium-2505                   | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-medium-2508                   | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-medium-2604                   | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-medium-3                      | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-medium-3-5                    | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-medium-3.5                    | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-medium-c21211-r0-75           | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-moderation-2411               | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-moderation-2603               | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-moderation-latest             | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-ocr-2503                      | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-ocr-2505                      | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-ocr-2512                      | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-ocr-3                         | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-ocr-3-0                       | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-ocr-4                         | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-ocr-4-0                       | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-ocr-4-1                       | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-ocr-latest                    | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-small-2501                    | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-small-2506                    | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-small-2603                    | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-tiny                          | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-tiny-2312                     | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-tiny-2407                     | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-vibe-cli-fast                 | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| mistral-vibe-cli-with-tools           | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| open-mistral-7b                       | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| open-mistral-nemo                     | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| open-mistral-nemo-2407                | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| pixtral-12b                           | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| pixtral-12b-2409                      | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| pixtral-large-2411                    | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| pixtral-large-latest                  | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| voxtral-mini-2507                     | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| voxtral-mini-2602                     | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| voxtral-mini-latest                   | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| voxtral-mini-realtime-2602            | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| voxtral-mini-realtime-latest          | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| voxtral-mini-transcribe-2507          | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| voxtral-mini-transcribe-3             | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| voxtral-mini-transcribe-3-0           | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| voxtral-mini-transcribe-3-1           | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| voxtral-mini-transcribe-realtime-2602 | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| voxtral-mini-transcribe-realtime-3-0  | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| voxtral-mini-transcribe-realtime-3-1  | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| voxtral-mini-tts-2603                 | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| voxtral-mini-tts-3                    | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| voxtral-mini-tts-3-0                  | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| voxtral-mini-tts-3-1                  | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| voxtral-mini-tts-latest               | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| voxtral-small-2507                    | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| voxtral-small-transcribe-3            | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| voxtral-small-transcribe-3-0          | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| voxtral-small-transcribe-3-1          | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| zai-glm-5                             | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| zai-glm-5-2                           | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| zai-glm-5-3                           | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| zai-glm-5-3-flash                     | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| zai-glm-5-4                           | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| zai-glm-latest                        | ?       | ?        | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |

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
- 📄: PDF: process a PDF as input, possibly with OCR
- 📸: Image: process an image as input; most providers support PNG, JPG, WEBP and non-animated GIF, or generate images
- 🎤: Audio: process an audio file (e.g. MP3, WAV, Flac, Opus) as input, or generate audio
- Tool: Tool calling, using [genai.ToolDef](https://pkg.go.dev/github.com/maruel/genai#ToolDef); best is ✅🪨🕸️🔀
    - 🪨: Tool calling can be forced; aka you can force the model to call a tool. This is great.
- JSON: ability to output JSON in free form, or with a forced schema specified as a Go struct
    - ✅: Supports both free form and with a schema
    - []: Also supports an array at the root of the schema, most providers require an object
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

## Warnings

- Mistral supports more than what the client currently supports.
- Tool calling is excellent and unbiased for non "mini" models.
- PDF doesn't support inline document while images do.
- Rate limit depends on your tier: https://docs.mistral.ai/deployment/laplateforme/tier/
