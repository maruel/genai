# Test, lint, and format the repository.

.DEFAULT_GOAL := help
.DELETE_ON_ERROR:

GCL := custom-gcl$(if $(filter Windows_NT,$(OS)),.exe)

.PHONY: help test fix verify lint-variants git-hooks

# Build the linter with its plugins.
$(GCL): .custom-gcl.yml Makefile go.mod
	@version=$$(go list -m -f '{{.Version}}' github.com/golangci/golangci-lint/v2) && \
		go tool golangci-lint custom --version "$$version"

# custom-gcl run also checks the gofmt and goimports formatters configured in
# .golangci.yml.
verify: $(GCL)
	@go tool release check
	@go mod tidy -diff
	@go run github.com/rhysd/actionlint/cmd/actionlint@v1.7.12
	@./$(GCL) config verify
	@./$(GCL) run --show-stats=false ./...
	@go tool addlicense -ignore '.venv/**' -ignore '.ruff_cache/**' -ignore 'examples/**' -ignore '**/testdata/**' -check .
	@uv run --locked ruff check --quiet .
	@uv run --locked ruff format --check --quiet .
	@go tool shfmt -d $$(git ls-files '*.sh' 'scripts/hooks/*')
	@python3 scripts/lint_binaries.py
	@python3 scripts/lint_recordings.py
	@python3 scripts/update_agents_file_index.py --check
	@python3 -m unittest discover -s providers/claudecode -p 'test_*.py'

# verify lints the Linux build. This lints the _windows.go files. It stays out of
# verify to keep it fast; CI runs it after verify.
lint-variants: $(GCL)
	@GOOS=windows ./$(GCL) run --show-stats=false ./...

fix: $(GCL)
	@go mod tidy
	@# The standalone fixer can move methods across files.
	@go run github.com/maruel/methodfilecheck/cmd/methodfilecheck@$$(awk '/maruel\/methodfilecheck$$/ {getline; print $$2}' .custom-gcl.yml) -fix ./...
	@./$(GCL) run --show-stats=false --fix ./...
	@./$(GCL) fmt
	@uv run --locked ruff check --quiet --fix .
	@uv run --locked ruff format . >/dev/null
	@go tool shfmt -w $$(git ls-files '*.sh' 'scripts/hooks/*')
	@python3 scripts/update_agents_file_index.py

test:
	@go test -covermode=count -coverprofile coverage.txt ./...

git-hooks:
	@./scripts/install-git-hooks.sh

help:
	@echo 'genai - Go library for talking to LLM providers'
	@echo ''
	@echo 'Available targets:'
	@printf '  %-18s - %s\n' 'make fix' 'Apply every autofix, then refresh the file index'
	@printf '  %-18s - %s\n' 'make verify' 'Static gate: gofmt, ruff, shfmt, licenses, binaries, docs'
	@printf '  %-18s - %s\n' 'make lint-variants' 'Lint the Windows Go files that verify skips (CI runs it)'
	@printf '  %-18s - %s\n' 'make test' 'Run Go tests with coverage'
	@printf '  %-18s - %s\n' 'make git-hooks' 'Install git hooks'
