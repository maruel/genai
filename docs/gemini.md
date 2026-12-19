# Scoreboard

## Realtime

| Model                                         | ➛In    | Out➛   | Tool | Cancel | Input transcript | Voices | Hz in/out | Limits | Usage |
| --------------------------------------------- | ------ | ------ | ---- | ------ | ---------------- | ------ | --------- | ------ | ----- |
| gemini-3.8-live                               | 🎤💬📸 | 🎤     | ✅⏳ | ❌     | auto             | 2150   | 16k/24k   | ❌     | ✅    |
| gemini-3.8-live-extended-thinking🧠            | 🎤💬📸 | 🎤     | ✅   | ❌     | auto             | 30     | 16k/24k   | ❌     | ✅    |
| gemini-4-live🧠                                | 🎤💬📸 | 🎤     | ✅   | ❌     | auto             | 2150   | 16k/24k   | ❌     | ✅    |
| gemini-4-live                                 | 🎤💬📸 | 🎤     | ✅⏳ | ❌     | auto             | 2150   | 16k/24k   | ❌     | ✅    |
| gemini-live-1                                 | 🎤💬📸 | 🎤     | ✅⏳ | ❌     | auto             | 2150   | 16k/24k   | ❌     | ✅    |
| gemini-live-duplex-1                          | 🎤📸   | 🎤     | ✅⏳ | ❌     | auto             | 30     | 16k/24k   | ❌     | ✅    |
| gemini-2.5-flash-native-audio-latest          | ?      | ?      | ?    | ?      | ?                | ?      | ?         | ?      | ?     |
| gemini-2.5-flash-native-audio-preview-09-2025 | ?      | ?      | ?    | ?      | ?                | ?      | ?         | ?      | ?     |
| gemini-2.5-flash-native-audio-preview-12-2025 | ?      | ?      | ?    | ?      | ?                | ?      | ?         | ?      | ?     |
| gemini-3.5-live-translate-preview             | ?      | ?      | ?    | ?      | ?                | ?      | ?         | ?      | ?     |
| gemini-4-live-translate                       | ?      | ?      | ?    | ?      | ?                | ?      | ?         | ?      | ?     |
| gemini-robotics-er-2-streaming-preview        | ?      | ?      | ?    | ?      | ?                | ?      | ?         | ?      | ?     |

<details>
<summary>‼️ Click here for the legend of columns and symbols</summary>

- 🧠 after the model: the thinking-mode row
- ✅: Implemented and works great
- ❌: Not supported by genai. The provider may support it, but genai does not (yet). Please send a PR to add
  it!
- ?: Queued: not measured yet
- 💬: Text
- 📸: Image: process an image as input; most providers support PNG, JPG, WEBP and non-animated GIF, or generate images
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

## Transcription

| Model                      | ➛In   | Out➛   | Drafts | Input language | Hz in | Limits | Usage |
| -------------------------- | ----- | ------ | ------ | -------------- | ----- | ------ | ----- |
| gemini-3.5-transcribe-live | 🎤    | 💬     | ✅     | hint           | 16k   | ❌     | ❌    |
| gemini-transcribe-live-1   | 🎤    | 💬     | ✅     | hint           | 16k   | ❌     | ❌    |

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

| Model                              | Mode      | ➛In        | Out➛   | Tool     | JSON | Batch | File | Cite | Text | Probs | Limits | Usage | Finish |
| ---------------------------------- | --------- | ---------- | ------ | -------- | ---- | ----- | ---- | ---- | ---- | ----- | ------ | ----- | ------ |
| gemini-4-carbon🥇                   | Sync🧠     | 🎤🎥💬📄📸 | 💬     | ✅🪨🕸️🔀 | ✅[] | ❌    | ✅   | ❌   | 🌱🛑  | ❌    | ❌     | ✅    | ✅     |
| gemini-4-carbon🥇                   | Stream🧠   | 🎤🎥💬📄📸 | 💬     | ✅🪨🕸️🔀 | ✅[] | ❌    | ✅   | ❌   | 🌱🛑  | ❌    | ❌     | ✅    | ✅     |
| gemini-4-neon🥈                     | Sync🧠     | 🎤💬📄📸   | 💬     | ✅🪨🕸️🔀 | ✅[] | ❌    | ✅   | ❌   | 🌱🛑  | ❌    | ❌     | ✅    | ✅     |
| gemini-4-neon🥈                     | Stream🧠   | 🎤💬📄📸   | 💬     | ✅🪨🕸️🔀 | ✅[] | ❌    | ✅   | ❌   | 🌱🛑  | ❌    | ❌     | ✅    | ✅     |
| gemini-4-helium🥉                   | Sync🧠     | 🎤🎥💬📄📸 | 💬     | ✅🪨🕸️🔀 | ✅[] | ❌    | ✅   | ❌   | 🌱🛑  | ❌    | ❌     | ✅    | ✅     |
| gemini-4-helium🥉                   | Stream🧠   | 🎤🎥💬📄📸 | 💬     | ✅🪨🕸️🔀 | ✅[] | ❌    | ✅   | ❌   | 🌱🛑  | ❌    | ❌     | ✅    | ✅     |
| gemini-4-hydrogen                  | Sync🧠     | 🎤🎥💬📄📸 | 💬     | ✅🪨🕸️🔀 | ✅[] | ❌    | ✅   | ❌   | 🌱🛑  | ❌    | ❌     | ✅    | ✅     |
| gemini-4-hydrogen                  | Stream🧠   | 🎤🎥💬📄📸 | 💬     | ✅🪨🕸️🔀 | ✅[] | ❌    | ✅   | ❌   | 🌱🛑  | ❌    | ❌     | ✅    | ✅     |
| gemini-decision-1                  | SystemOne | 💬📸       | 🎯      | ❌       | ❌   | ❌    | ❌   | ❌   | ❌   | ❌    | ❌     | ✅    | ❌     |
| gemini-embedding-2                 | Embed     | 🎤💬📸     | 🧬      | ❌       | ❌   | ❌    | ❌   | ❌   | ❌   | ❌    | ❌     | ✅    | ❌     |
| gemini-flash-lite-latest           | Sync🧠     | 🎤🎥💬📄📸 | 💬     | ✅🪨🕸️🔀 | ✅[] | ❌    | ✅   | ❌   | 🌱🛑  | ❌    | ❌     | ✅    | ✅     |
| gemini-flash-lite-latest           | Stream🧠   | 🎤🎥💬📄📸 | 💬     | ✅🪨🕸️🔀 | ✅[] | ❌    | ✅   | ❌   | 🌱🛑  | ❌    | ❌     | ✅    | 💨     |
| antigravity-preview-05-2026        | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| antigravity-preview-09-2026        | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| antigravity-preview-latest         | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| aqa                                | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| deep-research-max-preview-04-2026  | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| deep-research-preview-04-2026      | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| embedding-001                      | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| embedding-gecko-001                | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-3-flash-preview             | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-3-pro-image                 | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-3-pro-image-preview         | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-3-pro-preview               | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-3.1-flash-image             | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-3.1-flash-image-preview     | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-3.1-flash-lite              | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-3.1-flash-lite-image        | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-3.1-flash-lite-preview      | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-3.1-flash-tts-preview       | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-3.1-pro-preview             | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-3.1-pro-preview-customtools | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-3.5-flash                   | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-3.5-flash-lite              | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-3.5-transcribe              | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-3.6-flash                   | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-3.7-flash                   | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-3.8-flash                   | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-3.8-flash-lite-tts          | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-3.8-flash-tts               | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-4-argon                     | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-decision-2                  | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-embedding-exp               | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-embedding-exp-03-07         | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-exp-1206                    | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-flash-latest                | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-helium                      | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-nano-banana-2.1             | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-nano-banana-3               | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-omni-1.1-flash              | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-omni-1.2-flash              | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-omni-flash-preview          | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-pro-latest                  | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-robotics-er-1.5-preview     | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-robotics-er-1.6-preview     | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-robotics-er-2-preview       | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemini-transcribe-1                | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemma-3-12b-it                     | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemma-3-1b-it                      | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemma-3-27b-it                     | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemma-3-4b-it                      | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemma-3n-e2b-it                    | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemma-3n-e4b-it                    | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemma-4-26b-a4b-it                 | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| gemma-4-31b-it                     | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| genie-4                            | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| lyria-3-clip-preview               | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| lyria-3.5                          | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| lyria-4                            | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| lyria-realtime-exp                 | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| text-embedding-004                 | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| veo-2.0-generate-001               | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| veo-3.0-fast-generate-001          | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| veo-3.0-generate-001               | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| veo-3.1-fast-generate-preview      | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| veo-3.1-generate-preview           | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| veo-3.1-lite-generate-preview      | ?         | ?          | ?      | ?        | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |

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
- 📄: PDF: process a PDF as input, possibly with OCR
- 📸: Image: process an image as input; most providers support PNG, JPG, WEBP and non-animated GIF, or generate images
- 🎤: Audio: process an audio file (e.g. MP3, WAV, Flac, Opus) as input, or generate audio
- 🎥: Video: process a video (e.g. MP4) as input, or generate a video (e.g. Veo 3)
- 💨: Feature is flaky (Tool calling) or inconsistent (Usage or Finish reason is not always reported)
- Tool: Tool calling, using [genai.ToolDef](https://pkg.go.dev/github.com/maruel/genai#ToolDef); best is ✅🪨🕸️🔀
    - 🪨: Tool calling can be forced; aka you can force the model to call a tool. This is great.
    - 🕸️: Web search
    - 🔀: Supports messages and tool calls out of order
- JSON: ability to output JSON in free form, or with a forced schema specified as a Go struct
    - ✅: Supports both free form and with a schema
    - []: Also supports an array at the root of the schema, most providers require an object
- Batch: Process asynchronously batches during off peak hours at a discounts
- Text: Text features
    - '🌱': Seed option for deterministic output
    - '🛑': Stop sequence to stop generation when a token is generated
- File: Upload and store large files via a separate API
- Cite: Citation generation from a provided document, specially useful for RAG
- Probs: Return logprobs to analyse each token probabilities
- Limits: Returns the rate limits, including the remaining quota
- Usage: Reports token usage, or billed duration for a realtime session
</details>

## Warnings

- Gemini removed reasoning in January 2025 and announced they will add a summarized version within 2025.
- Not all features supported by Gemini are implemented, there's just so many.
- Tool calling is excellent and unbiased for non "-lite" models.
- Files can be referenced by URL but only if they have been uploaded via the file API, which is not implemented yet.
- Rate limit is based on how much you spend per month: https://ai.google.dev/gemini-api/docs/rate-limits
