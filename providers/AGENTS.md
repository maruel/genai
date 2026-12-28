# All providers and provider development guide

When investigating a feature or doing gap analysis compared to an official SDK, first do a git clone to
investigate more efficiently. Only then look at the online documentation to confirm if needed.

## Implementing a New Provider

1. **Create package structure**:
   ```
   providers/newprovider/
   ├── client.go               # Main client implementation
   ├── client_external_test.go # Unit tests
   └── testdata/               # Recorded HTTP interactions
   ```

2. **Implement required interfaces**: For a new `Client`, implement the relevant interfaces from the `genai`
   package that start with `Provider`. Use go doc to get the up to date list. Ensure that the provider
   implements all necessary methods for the interfaces it claims to support.

3. **Handle provider-specific features**:
   - Map genai types to provider-specific API structures
   - Implement proper error handling for rate limits, auth, etc
   - Support streaming if the provider offers it
   - Handle provider-specific limitations gracefully
   - Implement `Raw` suffix methods for raw API access

### Provider DTOs

Source wire, config, and launch-patch DTOs from a stable released tag of the official SDK or provider
source (skip `-alpha`, `-beta`, and `-rc` prerelease tags unless explicitly requested). Record the
repository, tag, and commit in the file header. Provide typed structs for known payloads and typed
string enums for known identifiers, while keeping extensible payload fields open (e.g. `any`) so
callers can pass upstream types genai has not modeled yet.

### CLI provider options

CLI providers (antigravity, claudecode, codex, dsh, opencode, pi) take process settings
through a package-level `ProviderOption` passed to `New(ctx, ...)`. Per-call thinking uses the shared
`genai.EffortLevel` and `genai.ReasoningOutput` options. Keep native effort enums in DTO files and map
shared levels explicitly to supported native values.
OpenCode also supports per-call `Mode`.

- `DangerouslySkipPermissions bool`: approve every tool permission request. The default rejects or fails
  them.
- `Skills bool`: enable skill and slash-command expansion. The default disables it.
- `ExtraArgs []string`: appended after the provider's arguments. `Validate` rejects the flags that drive the
  protocol with `msgutil.CheckExtraArgs`.

Omit a field the CLI cannot honor. Keep CLI-specific settings (`Mode`, `Sandbox`, `Tools`) as extra fields.

### Authentication

- Support environment variables for API keys
- Handle different auth mechanisms (API key, OAuth, etc.)
- Provide clear error messages for auth failures

### Feature Support

- Clearly document which features each provider supports
- Use the feature matrix in README.md as reference
- Implement graceful degradation for unsupported features

## Testing

### Prefer recorded HTTP tests

Provider tests primarily use recorded HTTP interactions. Add coverage through the existing recording tests
before adding unit tests. Keep a unit test case only when it adds measured production code coverage beyond
the recording tests and the other retained unit tests. Prefer extending an existing test with the necessary
case instead of adding another test function.

Apply this rule to individual subtests and table entries, not just top-level test functions. Compare coverage with and
without each candidate against the combined retained suite, including imported production packages with
`-coverpkg=github.com/maruel/genai/...`. Remove redundant cases sequentially so mutually redundant tests are not all
deleted. Assertions about different values or JSON fields alone do not justify cases that add no production coverage.
Exception: keep a case that adds no measured coverage when it is the only test of a required behavior that no recording
reaches, such as an opt-out, a limit or a no-retry rule; name that behavior in the case's first comment line. Coverage
is evidence of execution, not proof of correct assertions; retained cases must also verify the behavior on their
additional paths. Fixture-integrity checks protect the recording tooling and remain separate from this library unit-test
cutoff.

### No child processes

Mandatory: tests must not start child processes unless `RECORD` is set. CLI provider tests replay
`.ndjson` fixtures through `internaltest.NewSubprocessRecorder`; outside `RECORD` mode a missing fixture
fails the call instead of launching the CLI. Do not test exec plumbing by re-executing the test binary or
by placing fake executables on `PATH`.

### Test Data Management

- Store test data in `testdata/` directories
- Use descriptive filenames for test cases
- Include both positive and negative test cases
- Keep test data minimal but comprehensive

### HTTP Recording

- Use package internal/internaltest for HTTP recording, it sanitizes sensitive data (API keys, personal info)
- Update recordings when API changes
- Test both success and error scenarios
- Mandatory: **NEVER** create or manually edit recording files under `testdata/`, including cassette YAML
  files and subprocess `.ndjson` recordings. Regenerate them through the appropriate recorder with
  `RECORD=failure_only go test`. The cassette matcher compares requests byte-for-byte (body, headers,
  content-length, proto), and hand-crafted recordings are fragile and unreliable.
- When tests fail due to stale or missing cassettes, re-record them with
  `RECORD=failure_only go test ./<directory>`. **Always default to `RECORD=failure_only`** (only re-records
  failed cassettes). For surgical re-recording, delete the specific cassette files that need updating, then
  run `RECORD=failure_only go test ./<directory>`.
- Use `-run` to scope recording to specific tests.
- A realtime scenario also stores its probe outcomes (passed, skipped or failed, with the reason) in
  `Realtime-probes.json` beside its `Realtime-*.ndjson` sessions. A replay fails when an outcome differs.
  The run that records a session rewrites the file. When a code change alters an outcome while the sessions
  still replay, delete only that file, rerun with `RECORD=failure_only` and review the diff.
- When recording smoketests against live APIs, run fewer models at a time (use `-run`) to avoid exceeding
  the default 10-minute `go test` timeout. Reasoning models in particular can generate tens of thousands
  of tokens per test, making a full recording run take 20+ minutes.

### Smoke Testing with Automatic Scoreboard Updates

The smoke test framework supports automatic updating of `scoreboard.json` files when test results change.
This is particularly useful when provider capabilities evolve.

- **Unit tests**: Test individual functions and methods
- **Smoke tests**: Test against live services with recorded traces
- **Functionality tests**: Test provider capabilities systematically

### Editing scoreboard.json

For most hosted providers, keep one SOTA (gold), one Good (silver), and one Cheap (bronze) tested scenario for
each supported output modality. Good should be the balanced default model: cheaper or lower latency than SOTA,
but more capable than Cheap. Only omit a tier when the provider does not expose a distinct model for that
modality, and document the reason in the scenario comments or provider notes.

You may manually edit the **metadata fields** in `scoreboard.json`: `country`, `dashboardURL`, and
`warnings`. These are not derived from tests and can be corrected directly.

You may also move a model between tested and untested scenarios, or set the SOTA/Good/Cheap tier metadata. For
example, move a model from the untested bucket into a tested scenario when you know it shares capabilities with
the models already there, promote a balanced model to Good, or move it back to untested when recordings are
stale. After any such change, re-run the tests to validate.

**DO NOT manually edit the model feature data** (the `scenarios` array with model capabilities, supported
modalities, etc.) **or use `jq` to update it.** Always use `go test -update-scoreboard` instead:

```bash
go test ./providers/<provider> -update-scoreboard
```

The test framework automatically discovers models, records interactions, and updates the scoreboard correctly.

After updating any `scoreboard.json`, run `go generate ./...` to regenerate the documentation files (e.g.
`docs/*.md`).

### Add a new model to scoreboard.json

1. Confirm that fresh model discovery lists the model. Refresh the CLI model cache when needed.
2. Remove the model from its untested scenario. Add a separate scenario with an empty `GenSync`,
   `GenStream`, or `SystemOne` marker. Use `SystemOne` for typed decision models. Set `reason` when testing reasoning:

   ```json
   {
     "models": ["provider/model-id"],
     "reason": true,
     "GenSync": {}
   }
   ```

   The empty marker requests qualification. Do not copy capability fields or add a temporary `Qualify`
   option to `client_external_test.go`. Use one model per scenario to test each model.
3. Record and generate its capabilities:

   ```bash
   RECORD=failure_only go test ./providers/<provider> -timeout=60m -update-scoreboard
   ```

   Inspect the generated scenario and recordings. Set tier metadata only after qualification succeeds.
4. Run `go generate ./...`, then `go test ./providers/<provider>` to verify playback.

## TODO

- When updating a provider's `Warmup.yaml` (model list), always verify that the SOTA/Good/Cheap model
  selection logic (`selectBestTextModel`, `selectBestImageModel`, etc.) resolves to the correct latest
  models. New models regularly become available and the selection logic must match.
