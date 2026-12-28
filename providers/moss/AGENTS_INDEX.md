# MOSS-Live: full-duplex realtime sessions, WebRTC peers, playback record

Generated from first-line comments by `scripts/update_agents_file_index.py`. Do not edit below the heading.

- `AGENTS.md`: MOSS (MOSI)
- `client.go`: MOSS-Live client: full-duplex realtime voice, WebRTC peer, PCM16 sample rates
- `client_external_test.go`: Tests for the MOSS provider client against recorded realtime sessions.
- `docs/WEBRTC.md`: MOSS Live over WebRTC: server-issued grants, client-held control
- `playback.go`: Playback record of MOSS-Live WebRTC sessions: tells MOSS which speech the client played, from the client's receiver counters.
- `realtime.go`: MOSS-Live full-duplex conversation sessions over a WebSocket or a WebRTC client's relayed data channels.
- `realtime_dto.go`: Wire types for MOSS-Live realtime session setup and conversation events.
- `realtime_external_test.go`: Tests MOSS-Live sessions against a scripted WebSocket peer.
- `realtime_peer.go`: MOSS-Live WebRTC peers: the server obtains a grant, posts the client's offer and controls the session over the relayed data channels.
- `realtime_peer_external_test.go`: Tests MOSS-Live WebRTC peers against scripted RTC endpoints and a scripted client relay, and their playback record against a trace of MOSS's browser SDK.
