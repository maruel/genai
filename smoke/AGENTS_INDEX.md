# Smoke probes: chat, embeddings, System One, realtime, speech, transcription, tools, recorders, scoreboard updates

Generated from first-line comments by `scripts/update_agents_file_index.py`. Do not edit below the heading.

- `embeddings.go`: Smoke qualification for text and media embeddings.
- `embeddings_test.go`: Tests for embedding qualification and failed probes.
- `export_test.go`: Shortens the realtime async-tool wait for scripted sessions.
- `family.go`: probe families: Chat, Embed, SystemOne, Realtime wires, model fit, section runs
- `realtime.go`: Core realtime session probes, gated on reported capabilities.
- `realtime_test.go`: Tests for the core realtime smoke probes.
- `recorder.go`: smoke Recorder seam: HTTP, WebSocket, subprocess recorders, client factories, specs
- `recorder_test.go`: Tests for the recorder seam.
- `smoke.go`: chat smoke probes: text, multimodal input, image, audio and video output, functionality merging
- `smoketest/smoketest.go`: scoreboard test runner: -update-scoreboard, section qualification, scoreboard merge, recording cleanup
- `smoketest/smoketest_test.go`: Tests for the smoke test scoreboard updater.
- `speech.go`: Realtime speech fixtures and PCM helpers.
- `speech_internal_test.go`: Internal tests for realtime fixture parsing.
- `speech_test.go`: Tests for realtime speech audio helpers.
- `systemone.go`: Smoke qualification for typed System One decision inference.
- `systemone_test.go`: Tests for System One qualification and failed live requests.
- `tools.go`: Smoke testing utilities.
- `tools_test.go`: Tests for interactive chronological conversations with deferred tool results.
- `transcription.go`: Transcription session probes for genai.RealtimeOptionTranscription.
