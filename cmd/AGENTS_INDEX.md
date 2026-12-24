# Commands: cache-mgr, list-models, llama-serve, scoreboard

Generated from first-line comments by `scripts/update_agents_file_index.py`. Do not edit below the heading.

- `cache-mgr/main.go`: cache-mgr CLI: provider file cache listing, deletion
- `list-models/main.go`: list-models CLI: provider model listing, strict mode
- `llama-serve/README.md`: llama-serve
- `llama-serve/main.go`: llama-serve CLI: HuggingFace GGUF model download, llama-server launch
- `scoreboard/list.go`: scoreboard CLI list view: models, modalities, functionality, realtime capabilities
- `scoreboard/main.go`: scoreboard CLI entry point: flags, list, table or single-model smoke selection
- `scoreboard/main_test.go`: Tests for the scoreboard command.
- `scoreboard/smoke.go`: Smoke testing for the scoreboard command.
- `scoreboard/table.go`: scoreboard CLI table view: legend, summary, per-provider chat, embed, SystemOne, realtime rows
- `scoreboard/table_test.go`: Tests for the scoreboard table rows.
