# llama.cpp: llama-server client, launcher, realtime, speech, transcription, System One

Generated from first-line comments by `scripts/update_agents_file_index.py`. Do not edit below the heading.

- `AGENTS.md`: Llama.cpp Provider
- `audio.go`: Speech generation and server property wire types.
- `audio_external_test.go`: Tests for speech request validation.
- `client.go`: llama-server client: chat, completion, embeddings, SystemOne, speech, tokenize, metrics, transcription
- `client_external_test.go`: Tests for the llama.cpp provider client.
- `dto.go`: Wire types for the llama-server native API.
- `dto_external_test.go`: Tests for llama.cpp provider DTOs.
- `dto_realtime.go`: llama.cpp realtime wire types for the OpenAI-compatible conversation protocol.
- `dto_realtime_test.go`: Tests for llama.cpp realtime wire types.
- `example_test.go`: Example usage of the llama.cpp provider.
- `llamacppsrv/command_other.go`: Subprocess creation on platforms without Windows console allocation.
- `llamacppsrv/command_windows.go`: Windows subprocess creation without a console window.
- `llamacppsrv/example_test.go`: Example usage of the llama.cpp server helper.
- `llamacppsrv/llamacppsrv.go`: llama-server launcher: llama.cpp release download, CUDA detection, cached executables, server config
- `llamacppsrv/llamacppsrv_test.go`: Tests for llamacppsrv.
- `realtime.go`: llama.cpp realtime setup, session ownership and error handling.
- `realtime_external_test.go`: Scripted native audio peers for llama.cpp realtime tests.
- `realtime_test.go`: Tests llama.cpp realtime session error paths with scripted peers.
- `transcription.go`: Dedicated live transcription through llama.cpp's streaming audio encoder,
- `transcription_external_test.go`: Tests dedicated live-ASR clients and sessions against native WebSocket peers.
