# Antigravity CLI: agy acp subprocess, stream-json wire types, tool type extraction

Generated from first-line comments by `scripts/update_agents_file_index.py`. Do not edit below the heading.

- `AGENTS.md`: Antigravity CLI Provider
- `client.go`: Antigravity provider: agy acp subprocess, ACP sessions, modes, custom agent
- `client_test.go`: Tests for the Antigravity CLI provider client.
- `dto.go`: Wire types for the Antigravity CLI stream-json protocol and error diagnostics.
- `internal/extracttypes/check.go`: Comparison of the agy tool argument structs with the genai tool inputs.
- `internal/extracttypes/main.go`: extracttypes CLI: struct type recovery from stripped agy binary, ACP rawInput drift check
