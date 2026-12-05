# Pending genai release notes

- Alibaba now supports `qwen-audio-3.1-realtime-flash` through
  `ConnectRealtime`, with streaming audio, transcripts, interruption, and
  tool calling. Select the model explicitly and use a Singapore
  (`DASHSCOPE_API_KEY_INTL`) or Beijing (`DASHSCOPE_API_KEY_CN`) key.
- `llama-serve` now downloads llama.cpp v1.1.1 by default. Use
  `-version v1.0.0` to keep using the previous release.
- The llama.cpp client decodes v1.1.1 model and server metadata and exposes
  named tool selection, speech controls, transcription prompts, and native
  System One media attachments on compatible models.
