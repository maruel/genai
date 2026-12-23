# OpenAI Responses Provider

- **Official Documentation**: https://platform.openai.com/docs/
- **Go SDK**: https://github.com/openai/openai-go
- **Reasoning**: https://developers.openai.com/api/docs/guides/reasoning
- **Free Reasoning Summaries**: https://openai.com/index/new-tools-and-features-in-the-responses-api/
- **WebSocket Mode**: https://developers.openai.com/api/docs/guides/websocket-mode
- **Realtime**: shared OpenAI GA `/v1/realtime`; see [openaibase](../openaibase/realtime_session.go), and
  [realtime_peer.go](../openaibase/realtime_peer.go) with [docs/WEBRTC.md](../openaibase/docs/WEBRTC.md) for WebRTC.
- **Live**: GPT-Live `/v1/live/sessions` (https://developers.openai.com/api/docs/guides/live); see
  [live.go](live.go), and [live_peer.go](live_peer.go) with [docs/WEBRTC.md](docs/WEBRTC.md) for WebRTC.
- **Decisions**: `POST /v1/decisions` (https://developers.openai.com/api/docs/guides/decisions); see
  [systemone.go](systemone.go).
