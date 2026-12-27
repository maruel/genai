# Pending genai release notes

- claudecode tracks Claude Code 2.1.358. `OutputUserMsg` gains
  `LocalCommandRun`, `CommandWire` gains `Source`, `RateLimitInfo` gains
  `UsageScopes`, system messages gain `UsageLimit` for a retry that waits for a
  usage limit, and hook inputs gain `Attachments`. `ToolResultMetadata` gains
  `WriteKind` and `Parts`; tasks gain `WakesOnMessage`.
