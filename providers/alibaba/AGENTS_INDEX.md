# Alibaba DashScope: chat, Qwen-Audio-Live, Qwen-Audio-Realtime, WebRTC peers

Generated from first-line comments by `scripts/update_agents_file_index.py`. Do not edit below the heading.

- `AGENTS.md`: Alibaba Cloud (DashScope / Model Studio)
- `client.go`: Alibaba DashScope client: OpenAI-compatible chat, regional backends, Qwen-Audio realtime, model listing
- `client_external_test.go`: Tests for the Alibaba provider client.
- `docs/WEBRTC.md`: Alibaba Qwen realtime over WebRTC: Live has a server control connection, the others need a client relay
- `dto.go`: Wire types for the Alibaba Cloud DashScope OpenAI-compatible chat API.
- `example_test.go`: Example usage of the Alibaba provider.
- `live.go`: Qwen-Audio-Live full-duplex sessions, controlled over a WebSocket.
- `live_dto.go`: Wire types for Qwen-Audio-Live session setup and conversation events.
- `live_peer.go`: Qwen-Audio-Live WebRTC peers: the server sends the client's offer over the WebSocket that then controls the session.
- `live_peer_external_test.go`: Tests Qwen-Audio-Live WebRTC peers against a scripted control WebSocket, without credentials.
- `realtime.go`: Qwen-Audio-Realtime conversation sessions over WebSocket.
- `realtime_dto.go`: Wire types for Qwen-Audio-Realtime setup and conversation events.
- `realtime_external_test.go`: Tests session behavior beyond the Qwen Audio realtime recordings.
