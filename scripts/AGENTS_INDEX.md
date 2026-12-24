# Scripts: Git hooks, binary and recording lint, recording refresh, weekly regeneration, file index

Generated from first-line comments by `scripts/update_agents_file_index.py`. Do not edit below the heading.

- `check-staged.sh`: Checks staged files and the file index before committing.
- `install-git-hooks.sh`: Configures this checkout to run the repository's versioned Git hooks.
- `lint_binaries.py`: Lint git-tracked files for unexpected binary data and executable files.
- `lint_recordings.py`: Lint git-tracked test recordings for credentials and account identifiers.
- `refresh_warmups.sh`: Script to refresh provider model-list and subprocess recordings.
- `regen_weekly.sh`: Script to regenerate weekly model scores for all providers.
- `update_agents_file_index.py`: AGENTS_INDEX.md generation, first-line topic validation
