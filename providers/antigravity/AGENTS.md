# Antigravity CLI Provider

Implements `genai.Provider` backed by the Google Antigravity CLI (`agy acp`). The package documentation in
`client.go` describes the protocol, sessions, and side effects; [`acp`](../../acp/acp.go) owns the shared
ACP engine and [`acp/dto.go`](../../acp/dto.go) owns the ACP wire types. `dto.go` retains the legacy
stream-json wire types for callers that still decode historical stream-json logs.

## Install

```sh
curl -fsSL https://antigravity.google/cli/install.sh | bash
agy  # sign in once interactively
```

The installer appends `~/.local/bin` to `PATH` in `~/.bashrc` and `~/.profile`. `agy` self-updates in the
background.

## References

- `agy changelog`: release notes, including print-mode and stream-json changes.
- https://github.com/google-antigravity/antigravity-sdk-python at v0.1.21, commit
  `f61cb2fa54a0a3c46dac690f32e4346995662297`: `google/antigravity/proto/localharness.proto` declares the
  messages that agy's stdout events project.

## Keeping DTOs in sync

`dto.go` matches agy 1.5.9. To check a new release:

1. Read `agy changelog` for print-mode and stream-json entries.
2. Dump the upstream structs and compare them with `dto.go`:
   `go run ./providers/antigravity/internal/extracttypes ~/.local/bin/agy`. Stdout events live in package
   `steps`, stdin messages in `printmode`. The tool supports Go 1.27 layouts only; update its size constants
   when agy moves to a toolchain that changes `internal/abi`.
   `go run ./providers/antigravity/internal/extracttypes -check ~/.local/bin/agy` compares the tool argument
   structs in package `tools` with `NewToolInput` and exits 1 on a difference. When it reports a missing
   struct, find the renamed one with `-re '^tools\.'` and update `toolArgs`.
3. Diff `localharness.proto` in the SDK against the pinned commit.
4. Record fresh fixtures with `RECORD=failure_only go test ./providers/antigravity/`. `TestStreamEvent`
   decodes every fixture line with unknown fields disallowed.

Enum values (`state`, `step_type`, `status`) are untyped strings upstream; the type descriptors do not list
them.

## Sign-in storage

The package documentation's sign-in storage section comes from disassembling agy 1.5.14. Its pclntab
keeps function names; GoReSym cannot locate the table, but `debug/gosym` reads it at the `f1ff ffff 0000 0108`
magic, and the code starts 0x80 bytes after the table's text start. In
`third_party/jetski/language_server/code_assist_client`, `keyring_detector_{ssh,container,dbus,termux,wsl}.go`
choose file storage, and `(*compositeTokenStorage).saveTokenWithExistingFileState` calls `purgeTokenStorage`
on the file storage, `(*cliFileTokenStorage).RemoveToken` and then `os.Remove`, after `writeKeyring` succeeds.
Recheck both on a new release. Outside the detector, agy reads the SSH variables only for interactive
sign-in, the clipboard, and terminal detection.

## localharness alternative

The SDK does not run agy. Its wheel bundles a separate Go binary, `localharness`, that authenticates with
`GEMINI_API_KEY` or Vertex AI instead of the agy subscription:

```mermaid
sequenceDiagram
    participant S as SDK
    participant H as localharness
    S->>H: stdin: uint32 LE length + InputConfig (binary proto)
    H-->>S: stdout: uint32 LE length + OutputConfig {port, api_key}
    S->>H: ws://localhost:port/ with x-goog-api-key
    S->>H: InitializeConversationEvent (protojson)
    H-->>S: OutputEvent{initialize_conversation_response}
    loop turn
        S->>H: InputEvent{user_input}
        H-->>S: OutputEvent{step_update | usage_update | tool_call | call_hook_request | ...}
    end
```

A provider driving it would support custom tools, a response schema, thinking deltas, and
policies that disable built-in tools, with DTOs generated from the protos. Costs: API key billing,
extracting the binary from the PyPI wheel, and a WebSocket transport that `subprocessrecord` does not record.

## Open questions

- Effect of `GEMINI_API_KEY` on agy: with a signed-in session, `/usage` reports the same subscription quota
  with and without the variable set.
