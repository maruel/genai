# OpenAI Responses: client, Codex authentication, GPT-Live, WebRTC peers, WebSocket, System One, API gap analysis

Generated from first-line comments by `scripts/update_agents_file_index.py`. Do not edit below the heading.

- `AGENTS.md`: OpenAI Responses Provider
- `client.go`: OpenAI Responses client: conversations, compaction, files, WebSocket, realtime, GPT-Live, embeddings, SystemOne
- `client_external_test.go`: Tests for the OpenAI Responses provider client.
- `client_test.go`: Tests for client_internal.go
- `codex.go`: Codex subscription authentication and request policy for Responses.
- `codex_auth.go`: File-backed Codex credential loading and OAuth renewal.
- `codex_external_test.go`: Tests direct Codex authentication through the existing Responses provider.
- `codex_test.go`: Tests Codex file credentials, renewal, confinement, and terminal events.
- `docs/WEBRTC.md`: GPT-Live over WebRTC: the server signals, attaches a sideband and locks the client channel
- `docs/gap_analysis.md`: OpenAI Responses API: Gap Analysis & Improvement Plan
- `dto.go`: Wire types for the OpenAI Responses and shared OpenAI API endpoints.
- `dto_live.go`: OpenAI Live (/v1/live/sessions) wire types.
- `live.go`: OpenAI GPT-Live full-duplex sessions over /v1/live/sessions.
- `live_peer.go`: GPT-Live WebRTC peers: the server posts the client's offer and controls the session over a sideband.
- `live_peer_test.go`: Tests GPT-Live WebRTC peers against a scripted HTTP and sideband server, without credentials.
- `live_test.go`: Tests GPT-Live sessions against a scripted WebSocket peer, without credentials.
- `systemone.go`: OpenAI decision requests, sourced from github.com/openai/openai-go v4.15.0
- `systemone_external_test.go`: OpenAI decision wire types tests: state encoding, request limits, answer values
- `websocket.go`: WebSocket support for the OpenAI Responses API.
- `websocket_test.go`: Tests for websocket.go
