# Alibaba Cloud (DashScope / Model Studio)

- **Documentation**: https://docs.qwencloud.com/developer-guides/getting-started/introduction
- **Alibaba Cloud documentation**: https://www.alibabacloud.com/help/en/model-studio/
- **OpenAI Compatibility**: https://www.alibabacloud.com/help/en/model-studio/compatibility-of-openai-with-dashscope
- **Chat Completions API**: https://www.alibabacloud.com/help/en/model-studio/qwen-api-via-openai-chat-completions
- **Function Calling**: https://www.alibabacloud.com/help/en/model-studio/qwen-function-calling
- **Web Search**: https://docs.qwencloud.com/developer-guides/text-generation/web-search
- **Models**: https://www.alibabacloud.com/help/en/model-studio/models
- **Thinking and Budgets**: https://help.aliyun.com/en/model-studio/deep-thinking

DashScope exposes an OpenAI-compatible endpoint at:

- International: `https://dashscope-intl.aliyuncs.com/compatible-mode/v1`
- US: `https://dashscope-us.aliyuncs.com/compatible-mode/v1`

No official Go SDK. git clone the official Python SDK from https://github.com/dashscope/dashscope-sdk-python to learn more.

API key env var: `DASHSCOPE_API_KEY` (keys are region-specific).

The OpenAI-compatible Chat Completions endpoint enables web search with `enable_search: true` and optionally
`search_options.search_strategy`. It does not return sources or citations; use a different Qwen API when those
are required.

Realtime: [realtime.go](realtime.go) for `qwen-audio-3.1-realtime-flash` over a WebSocket, and
[live_peer.go](live_peer.go) with [docs/WEBRTC.md](docs/WEBRTC.md) for `qwen-audio-3.1-live` over WebRTC.
