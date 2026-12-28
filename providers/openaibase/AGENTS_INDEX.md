# Shared OpenAI code: client operations, DTOs, realtime sessions, WebRTC peers, transcription

Generated from first-line comments by `scripts/update_agents_file_index.py`. Do not edit below the heading.

- `client.go`: Shared OpenAI-compatible client operations and DTOs.
- `client_test.go`: Tests for the shared OpenAI-compatible client operations.
- `docs/WEBRTC.md`: OpenAI Realtime over WebRTC: the server signals and controls the call over a sideband
- `dto.go`: OpenAI shared DTOs: service tier, reasoning effort, prompt cache, images, files, batches, embeddings, errors
- `dto_external_test.go`: Tests for shared OpenAI embedding wire unions and validation.
- `dto_realtime.go`: OpenAI GA realtime wire types.
- `dto_realtime_external_test.go`: Tests for OpenAI realtime session update wire types.
- `realtime.go`: OpenAI GA realtime session engine and correlation.
- `realtime_peer.go`: OpenAI Realtime WebRTC peers: the server posts the client's offer and controls the call over a sideband.
- `realtime_peer_external_test.go`: Tests OpenAI Realtime WebRTC peers against a scripted HTTP and sideband server, without credentials.
- `realtime_session.go`: OpenAI realtime session setup shared by the Chat and Responses clients.
- `realtime_session_test.go`: Tests for OpenAI realtime session options, setup validation, and provider events.
- `realtime_transcription.go`: OpenAI GA realtime transcription sessions as genai.RealtimeSession.
- `realtime_transcription_test.go`: Tests for OpenAI transcription session paths the recorded smoke probe never takes.
