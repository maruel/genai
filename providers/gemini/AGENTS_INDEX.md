# Gemini: REST client, Live, Live Interactions, WebRTC peers, speech, transcription, System One, voices, API gap analysis

Generated from first-line comments by `scripts/update_agents_file_index.py`. Do not edit below the heading.

- `AGENTS.md`: Google Gemini
- `client.go`: Gemini client: generateContent, streaming, caches, files, file search stores, batches, Interactions, embeddings
- `client_external_test.go`: Tests for the Gemini provider client.
- `docs/WEBRTC.md`: Gemini Live Interactions over WebRTC: tools and context ride the client's data channel
- `docs/analysis.md`: Gemini Provider: Current State Analysis
- `docs/improvement_plan.md`: Gemini Provider: Improvement Plan
- `docs/official_sdk_comparison.md`: Official Google Go SDK vs providers/gemini: Gap Analysis
- `docs/vertex_ai.md`: Vertex AI API Investigation
- `dto.go`: Wire types for the Google Gemini REST API.
- `dto_live_interactions.go`: Wire types for Gemini Live Interactions, the WebSocket transport of gemini-live-duplex-1.
- `dto_realtime.go`: Wire types for the Google Gemini Live API.
- `dto_realtime_test.go`: Tests for Gemini Live server message decoding.
- `dto_speech.go`: Wire types for Gemini Interactions speech, sourced from github.com/googleapis/go-genai
- `dto_test.go`: Tests for Gemini provider json schema.
- `dto_voices.go`: Wire types for Gemini voice catalog queries and metadata.
- `example_test.go`: Example usage of the Gemini provider.
- `live_interactions.go`: Gemini Live Interactions sessions for full-duplex models.
- `live_interactions_external_test.go`: Tests Gemini Live Interactions sessions against a scripted WebSocket peer.
- `live_peer.go`: Gemini Live Interactions WebRTC peers: the server creates the interaction, posts the client's offers and controls it over the relayed events channel.
- `live_peer_external_test.go`: Tests Gemini Live Interactions WebRTC peers against a scripted HTTP server and a fake relay, without credentials.
- `realtime.go`: Gemini Live sessions and normalized realtime event translation.
- `realtime_external_test.go`: Tests Gemini Live against a scripted WebSocket peer, without credentials.
- `speech.go`: Dedicated Gemini transcription and streamed text-to-speech through Interactions.
- `systemone.go`: Gemini decision requests, sourced from github.com/googleapis/go-genai v1.80.0
- `transcription.go`: Dedicated Gemini Live transcription with provisional and committed segments.
- `transcription_external_test.go`: Tests dedicated live-ASR clients against native WebSocket peers.
