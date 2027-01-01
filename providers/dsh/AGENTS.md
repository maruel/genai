# DeepSeek Harness CLI Provider

Implements `genai.Provider` backed by the DeepSeek Harness CLI (`dsh --profile acp`). The package
documentation and [`client.go`](client.go) own the protocol, model routes, sessions, and usage behavior;
[`acp`](../../acp/acp.go) owns the shared ACP engine and [`dto.go`](../../acp/dto.go)
owns the wire types.

## Install

```sh
npm install --global @deepseek-ai/dsh
export DEEPSEEK_API_KEY=...
dsh --profile acp
```

The first boot creates `$DSH_HOME/profiles/acp` from the shipped profile. The default profile routes
`deepseek-official` with model `deepseek-v4-flash`. Fixture recording requires `dsh` on `PATH`,
`DEEPSEEK_API_KEY`, and this profile; replay needs none of them. `$DSH_HOME` also stores the sessions that
`session/resume` restores, so keep it stable while recording multi-turn cases.

## Recording

```sh
RECORD=failure_only go test ./providers/dsh/
```

`TestClient/Scoreboard` records one fixture per probe under
`testdata/TestClient/Scoreboard/<provider>/<model>/`. The scoreboard tests `deepseek-v4-pro` and
`deepseek-flash`; `deepseek-v4-flash` is the default route, is covered by the client tests, and stays
untested. Model discovery requires network access to the configured provider catalog.

## Keeping DTOs in sync

The [`acp/dto.go`](../../acp/dto.go) header pins the DeepSeek Harness release and its ACP SDK. To check a
new release:

1. Clone https://github.com/deepseek-ai/deepseek-harness at the release tag.
2. Diff these sources against [`dto.go`](../../acp/dto.go):
   `packages/acp/acp/src/index.ts` (method dispatch and permissions),
   `packages/acp/acp/src/model-control.ts` (`model` and `reasoning_effort` options),
   `packages/acp/acp/src/updates.ts` (session updates), and
   `packages/acp/acp/src/codec.ts` (stop reasons).
3. Diff the ACP SDK schema at the pinned SDK commit.
4. Compare the tool parameters with the tool inputs in [`dto.go`](dto.go):
   `go run ./providers/dsh/internal/checktools <checkout>`. It exits 1 on a difference and lists the tools
   `NewToolInput` does not type. Update the pin in the tool input header of `dto.go`.
5. Check that `dsh --profile acp --dump-config` lists every entry that `patches` in
   [`client.go`](client.go) disables. dsh skips a patch for a missing entry, so a renamed entry, such as
   `session-log-deepseek`, is silently enabled again.
6. Record fresh fixtures and update the pin in the `acp/dto.go` header.

## References

- https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/acp/acp/README.md: ACP profile contract
- https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/cli-help.md: `dsh` command grammar
- https://agentclientprotocol.com: ACP specification
