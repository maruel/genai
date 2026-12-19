# Scoreboard

| Model       | Mode      | ➛In   | Out➛   | Tool | JSON | Batch | File | Cite | Text | Probs | Limits | Usage | Finish |
| ----------- | --------- | ----- | ------ | ---- | ---- | ----- | ---- | ---- | ---- | ----- | ------ | ----- | ------ |
| jev-latest🥇 | SystemOne | 💬    | 🎯      | ❌   | ❌   | ❌    | ❌   | ❌   | ❌   | ❌    | ❌     | ✅    | ❌     |
| jev-1.13.0  | ?         | ?     | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| jev-latest  | ?         | ?     | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |
| jev-preview | ?         | ?     | ?      | ?    | ?    | ?     | ?    | ?    | ?    | ?     | ?      | ?     | ?      |

<details>
<summary>‼️ Click here for the legend of columns and symbols</summary>

- ✅: Implemented and works great
- ❌: Not supported by genai. The provider may support it, but genai does not (yet). Please send a PR to add
  it!
- ?: Queued: not measured yet
- 💬: Text
- 🎯: Decision: typed answers returned by SystemOne
- Tool: Tool calling, using [genai.ToolDef](https://pkg.go.dev/github.com/maruel/genai#ToolDef); best is ✅🪨🕸️🔀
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

- TypeSafe answers typed questions through SystemOne and does not support text generation or streaming.
- The API does not report rate limits, but it enforces 1,200 requests per minute and 250,000 tokens per second for jev-1.13.0.
