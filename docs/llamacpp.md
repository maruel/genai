# Scoreboard

## Realtime

| Model                              | ➛In   | Out➛   | Tool | Cancel | Input transcript | Voices | Hz in/out | Limits | Usage |
| ---------------------------------- | ----- | ------ | ---- | ------ | ---------------- | ------ | --------- | ------ | ----- |
| LiquidAI/LFM3-Audio-2B-GGUF:Q4_K_M | 🎤💬  | 🎤💬   | 💨   | ✅     | ❌               | ❌     | 16k/24k   | ❌     | ✅    |
| LiquidAI/LFM3-Omni-2B-GGUF:Q4_K_M  | 🎤💬  | 🎤💬   | ✅   | ✅     | ❌               | ❌     | 16k/24k   | ❌     | ✅    |

<details>
<summary>‼️ Click here for the legend of columns and symbols</summary>

- ✅: Implemented and works great
- ❌: Not supported by genai. The provider may support it, but genai does not (yet). Please send a PR to add
  it!
- 💬: Text
- 🎤: Audio: process an audio file (e.g. MP3, WAV, Flac, Opus) as input, or generate audio
- 💨: Feature is flaky (Tool calling) or inconsistent (Usage or Finish reason is not always reported)
- Tool: A tool call and its result round trip
- Cancel: Cancels a running response
- Input transcript: Sends transcripts of the user's speech
- Voices: Number of voices the session accepts: the provider's voice-listing catalog when a catalog voice spoke, otherwise the documented voices
- Hz in/out: Native input and output sample rates; other accepted output rates in parentheses
- Limits: Returns the rate limits, including the remaining quota
- Usage: Reports token usage, or billed duration for a realtime session
</details>

## Transcription

| Model                                              | ➛In   | Out➛   | Drafts | Input language | Hz in | Limits | Usage |
| -------------------------------------------------- | ----- | ------ | ------ | -------------- | ----- | ------ | ----- |
| ggml-org/Voxtral-Mini-4B-Realtime-2602-GGUF:Q4_K_M | 🎤    | 💬     | ✅     | ❌             | 16k   | ❌     | ❌    |

<details>
<summary>‼️ Click here for the legend of columns and symbols</summary>

- ✅: Implemented and works great
- ❌: Not supported by genai. The provider may support it, but genai does not (yet). Please send a PR to add
  it!
- 💬: Text
- 🎤: Audio: process an audio file (e.g. MP3, WAV, Flac, Opus) as input, or generate audio
- Drafts: Sends transcripts before the final one
- Input language: Accepts RealtimeOptionAudio.InputLanguage
- Hz in: Native input sample rate
- Limits: Returns the rate limits, including the remaining quota
- Usage: Reports token usage, or billed duration for a realtime session
</details>

## Chat, embedding and decision

| Model                                                | Mode      | ➛In      | Out➛   | Tool   | JSON | Batch | File | Cite | Text | Probs | Limits | Usage | Finish |
| ---------------------------------------------------- | --------- | -------- | ------ | ------ | ---- | ----- | ---- | ---- | ---- | ----- | ------ | ----- | ------ |
| LiquidAI/LFM3-Audio-2B-GGUF:Q4_K_M                   | Sync🧠     | 🎤💬     | 💬     | ✅🪨🔀 | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ✅    | ❌     | ✅    | ✅     |
| LiquidAI/LFM3-Audio-2B-GGUF:Q4_K_M                   | Stream🧠   | 🎤💬     | 💬     | ✅🪨🔀 | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ✅    | ❌     | ✅    | ✅     |
| LiquidAI/LFM3-Omni-2B-GGUF:Q4_K_M                    | Sync      | 🎤🎥💬📸 | 💬     | ✅🪨🔀 | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ✅    | ❌     | ✅    | ✅     |
| LiquidAI/LFM3-Omni-2B-GGUF:Q4_K_M                    | Stream    | 🎤🎥💬📸 | 💬     | ✅🪨🔀 | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ✅    | ❌     | ✅    | ✅     |
| LiquidAI/LFM3-VL-2B-GGUF:Q4_K_M                      | Sync🧠     | 🎥💬📸   | 💬     | ✅🪨🔀 | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ✅    | ❌     | ✅    | ✅     |
| LiquidAI/LFM3-VL-2B-GGUF:Q4_K_M                      | Stream🧠   | 🎥💬📸   | 💬     | ✅🪨🔀 | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ✅    | ❌     | ✅    | ✅     |
| LiquidAI/LFM3-VL-2B-GGUF:Q4_K_M                      | Sync      | 🎥💬📸   | 💬     | ✅🪨   | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ✅    | ❌     | ✅    | ✅     |
| LiquidAI/LFM3-VL-2B-GGUF:Q4_K_M                      | Stream    | 🎥💬📸   | 💬     | 💨🪨   | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ✅    | ❌     | ✅    | ✅     |
| LiquidAI/d1-2B-GGUF:Q4_K_M                           | SystemOne | 💬📸     | 🎯      | ❌     | ❌   | ❌    | ❌   | ❌   | ❌   | ❌    | ❌     | ✅    | ❌     |
| ggml-org/Kev-4B-GGUF:Q4_K_M                          | SystemOne | 💬       | 🎯      | ❌     | ❌   | ❌    | ❌   | ❌   | ❌   | ❌    | ❌     | ✅    | ❌     |
| ggml-org/NVIDIA-Nemotron-3.5-Decision-8B-GGUF:Q4_K_M | SystemOne | 💬       | 🎯      | ❌     | ❌   | ❌    | ❌   | ❌   | ❌   | ❌    | ❌     | ✅    | ❌     |
| ggml-org/Qwen3-ASR-0.6B-GGUF:Q8_0                    | Sync      | 🎤💬     | 💬     | ❌     | 📐[]  | ❌    | ❌   | ❌   | 🌱📏🛑 | ✅    | ❌     | ✅    | ✅     |
| ggml-org/Qwen3-ASR-0.6B-GGUF:Q8_0                    | Stream    | 🎤💬     | 💬     | ❌     | 📐[]  | ❌    | ❌   | ❌   | 🌱📏🛑 | ✅    | ❌     | ✅    | ✅     |
| ggml-org/embeddinggemma-2-GGUF:Q8_0                  | Embed     | 🎤💬📸   | 🧬      | ❌     | ❌   | ❌    | ❌   | ❌   | ❌   | ❌    | ❌     | ✅    | ❌     |
| unsloth/gemma-4-E2B-it-GGUF:UD-Q4_K_XL               | Sync🧠     | 🎤🎥💬📸 | 💬     | ✅🪨   | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ✅    | ❌     | ✅    | ✅     |
| unsloth/gemma-4-E2B-it-GGUF:UD-Q4_K_XL               | Stream🧠   | 🎤🎥💬📸 | 💬     | ✅🪨   | ✅[] | ❌    | ❌   | ❌   | 🌱📏🛑 | ✅    | ❌     | ✅    | ✅     |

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
- 💬: Text
- 🎯: Decision: typed answers returned by SystemOne
- 🧬: Embedding: text vectors with qualified input order and semantic retrieval
- 📸: Image: process an image as input; most providers support PNG, JPG, WEBP and non-animated GIF, or generate images
- 🎤: Audio: process an audio file (e.g. MP3, WAV, Flac, Opus) as input, or generate audio
- 🎥: Video: process a video (e.g. MP4) as input, or generate a video (e.g. Veo 3)
- 💨: Feature is flaky (Tool calling) or inconsistent (Usage or Finish reason is not always reported)
- Tool: Tool calling, using [genai.ToolDef](https://pkg.go.dev/github.com/maruel/genai#ToolDef); best is ✅🪨🕸️🔀
    - 🪨: Tool calling can be forced; aka you can force the model to call a tool. This is great.
    - 🔀: Supports messages and tool calls out of order
- JSON: ability to output JSON in free form, or with a forced schema specified as a Go struct
    - ✅: Supports both free form and with a schema
    - 📐: Supports only a schema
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
