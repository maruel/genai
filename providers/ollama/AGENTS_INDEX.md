# Ollama: chat client, audio, System One, server launcher

Generated from first-line comments by `scripts/update_agents_file_index.py`. Do not edit below the heading.

- `AGENTS.md`: Ollama Provider
- `audio.go`: Audio endpoint requests and streamed response handling.
- `audio_external_test.go`: Tests for audio endpoint parameter validation and transport failures.
- `client.go`: Ollama client: chat, JSON streaming, SystemOne decisions, embeddings, model pull, version, ping
- `client_external_test.go`: Tests for the Ollama provider client.
- `dto.go`: Wire types for the Ollama chat API.
- `dto_external_test.go`: Tests for native Ollama embedding input shapes and validation.
- `example_test.go`: Example usage of the Ollama provider.
- `ollamasrv/example_test.go`: Example usage of the Ollama server helper.
- `ollamasrv/ollamasrv.go`: ollama server launcher: GitHub release download, process start
- `systemone.go`: Native Ollama System One request conversion and validation.
- `systemone_external_test.go`: Tests for native Ollama System One decisions and inline images.
