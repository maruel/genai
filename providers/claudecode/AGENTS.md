# Claude Code Provider

Implements `genai.Provider` backed by the Claude Code CLI subprocess.

## References

Source code:
- https://github.com/anthropics/claude-code

Current wire baseline:
- Claude Code CLI 2.1.346
- `@anthropic-ai/claude-agent-sdk` 0.3.346

Claude Code headless:
- https://code.claude.com/docs/en/headless: headless mode overview
- https://platform.claude.com/docs/en/agent-sdk/streaming-output: streaming protocol wire format
- git clone https://github.com/anthropics/claude-agent-sdk-python for SDK types (`src/claude_agent_sdk/types.py`)

## Keeping DTOs in sync

The published TypeScript SDK declaration is the authoritative released wire contract. Fetch the SDK version paired
with the Claude Code release above, then check that `dto.go` declares every discriminator, and every field reachable from the stdio messages,
control request and response payloads, and hook payloads:

```sh
npm pack @anthropic-ai/claude-agent-sdk@<version>
tar -xzf anthropic-ai-claude-agent-sdk-<version>.tgz
./extract_schema.py package/sdk.d.ts dto.go --version <version>
```

The SDK omits `@internal` messages and fields that the CLI still writes. The 2.1.346 `claude` binary ships its JavaScript as
bytecode, so its Zod schemas cannot be read from it. Find these fields by decoding recorded stream-json
output strictly: `NewOutputMsg` with `json.RejectUnknownMembers(true)` names each unknown field. Add a field when a log
shows it, and note that the SDK does not declare it.
