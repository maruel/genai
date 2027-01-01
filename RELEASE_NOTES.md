# Pending genai release notes

- claudecode decodes the `session_cron_list` that Claude Code 2.1.358 reports when
  a client connects: `InitializeWorkInFlight` gains `SessionCronList`.
- dsh no longer uploads its session log to DeepSeek. By default, DeepSeek Harness
  adds the log, with facts about the host, to each request to the official API. To
  keep the upload, pass a `--patch` in `dsh.ProviderOption.ExtraArgs` with a file that
  contains `[{"id":"session-log-deepseek","disabled":false}]`.
