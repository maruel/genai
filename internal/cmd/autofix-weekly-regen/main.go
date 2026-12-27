// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// autofix-weekly-regen CLI: pi agent repair of weekly model regeneration failures, PR push

// Command autofix-weekly-regen asks pi.dev to repair weekly model regeneration failures.
package main

import (
	"bytes"
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"os"
	"os/exec"
	"os/signal"
	"strings"
	"syscall"
	"unicode/utf8"
)

const (
	title  = "ci: auto-fix weekly model regeneration"
	prNote = "Generated automatically after weekly model regeneration failed.\n"
	// msgBegin and msgEnd delimit the commit message in the agent's reply.
	msgBegin = "<commit-message>"
	msgEnd   = "</commit-message>"
	prompt   = `The weekly model regeneration workflow failed for this repository.

Fix the repository so this command can complete:

    ./scripts/regen_weekly.sh

Constraints:
- Follow AGENTS.md.
- Keep the fix scoped to the weekly regeneration failure.
- Prefer deterministic schema, DTO, test, fixture, or regeneration fixes over broad refactors.
- If the failure is an unknown provider JSON field, update the typed DTO and tests.
- Run the failing command or the smallest relevant provider test after changes.
- Run commands with "go run" or write build output outside the repository; do not leave compiled binaries behind.
- Run gofmt when changing Go files.
- Do not commit, push, create a PR, inspect secrets, or print secret environment variables.

End your final reply with the commit message for your changes, with each delimiter alone on its line:

` + msgBegin + `
Imperative subject of at most 72 characters

Body wrapped at 80 columns: the root cause, the fix, and the checks you ran with their results. Say which
checks failed or were skipped. Put names that start with @ in backticks.
` + msgEnd
)

var forwardedEnvNames = [...]string{
	"ANTHROPIC_API_KEY",
	"BASETEN_API_KEY",
	"BFL_API_KEY",
	"CEREBRAS_API_KEY",
	"CLOUDFLARE_ACCOUNT_ID",
	"CLOUDFLARE_API_KEY",
	"COHERE_API_KEY",
	"DASHSCOPE_API_KEY",
	"DASHSCOPE_API_KEY_CN",
	"DASHSCOPE_API_KEY_INTL",
	"DASHSCOPE_API_KEY_US",
	"DEEPSEEK_API_KEY",
	"GEMINI_API_KEY",
	"GROK_API_KEY",
	"GROQ_API_KEY",
	"HUGGINGFACE_API_KEY",
	"MIMO_API_KEY",
	"MISTRAL_API_KEY",
	"OPENAI_API_KEY",
	"OPENROUTER_API_KEY",
	"POLLINATIONS_API_KEY",
	"TOGETHER_API_KEY",
	"TYPESAFE_API_KEY",
}

func main() {
	if err := mainImpl(); err != nil {
		log.Fatal(err)
	}
}

func mainImpl() error {
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM, os.Interrupt)
	defer stop()
	push := flag.Bool("push", false, "push the current branch and open or update a PR")
	provider := flag.String("provider", "openrouter", "pi provider")
	model := flag.String("model", "deepseek/deepseek-v4-flash", "pi model")
	thinking := flag.String("thinking", "high", "pi thinking level")
	flag.Parse()
	if flag.NArg() != 0 {
		return errors.New("unexpected arguments")
	}

	if _, err := exec.LookPath("md"); err != nil {
		return fmt.Errorf("md CLI not found on PATH: %w", err)
	}
	if *push {
		if _, err := exec.LookPath("gh"); err != nil {
			return fmt.Errorf("gh CLI not found on PATH: %w", err)
		}
	}
	before, err := output(ctx, "git", "rev-parse", "HEAD")
	if err != nil {
		return err
	}
	reply, err := runPiInMD(ctx, *provider, *model, *thinking)
	if err != nil {
		return err
	}
	msg, err := commitMessage(redact(reply))
	if err != nil {
		// The fix is still useful without a good description.
		log.Printf("keeping the default commit message: %v", err)
	} else if err := describeCommit(ctx, strings.TrimSpace(before), msg); err != nil {
		return err
	}
	if !*push {
		return nil
	}
	return pushPR(ctx, msg)
}

// runPiInMD runs the agent, whose changes md commits, and returns its standard output.
func runPiInMD(ctx context.Context, provider, model, thinking string) (string, error) {
	args := []string{"run", "-apply-patch"}
	args = appendEnvFlags(args, forwardedEnvNames[:]...)
	args = append(args,
		"--env", "PI_TELEMETRY=0",
		"pi", "--approve", "--no-session",
		"--provider", provider,
		"--model", model,
		"--thinking", thinking,
		"-p", prompt,
	)
	var stdout bytes.Buffer
	cmd := exec.CommandContext(ctx, "md", args...)
	cmd.Stdout = io.MultiWriter(os.Stdout, &stdout)
	cmd.Stderr = os.Stderr
	cmd.Stdin = os.Stdin
	if err := cmd.Run(); err != nil {
		return "", fmt.Errorf("md %s: %w", strings.Join(args, " "), err)
	}
	return stdout.String(), nil
}

// redact removes the forwarded credentials from s. GitHub masks secrets in logs but not in commits or PRs.
func redact(s string) string {
	for _, name := range forwardedEnvNames {
		if v := os.Getenv(name); v != "" {
			s = strings.ReplaceAll(s, v, "[redacted]")
		}
	}
	return s
}

// commitMessage extracts the last delimited commit message from the agent's reply.
func commitMessage(reply string) (string, error) {
	i := strings.LastIndex(reply, msgBegin+"\n")
	if i < 0 {
		return "", errors.New("the agent's reply has no commit message")
	}
	msg, _, ok := strings.Cut(reply[i+len(msgBegin):], "\n"+msgEnd)
	if !ok {
		return "", errors.New("the agent's commit message is not terminated")
	}
	msg = strings.TrimSpace(msg)
	subject, body, _ := strings.Cut(msg, "\n")
	if subject == "" {
		return "", errors.New("the agent's commit message is empty")
	}
	if n := utf8.RuneCountInString(subject); n > 120 {
		return "", fmt.Errorf("the agent's commit subject has %d characters, more than 120", n)
	}
	if body != "" && !strings.HasPrefix(body, "\n") {
		return "", errors.New("the agent's commit message has no blank line after the subject")
	}
	return msg + "\n", nil
}

// describeCommit replaces the message of the single commit that md created on top of before.
func describeCommit(ctx context.Context, before, msg string) error {
	n, err := output(ctx, "git", "rev-list", "--count", before+"..HEAD")
	if err != nil {
		return err
	}
	if n = strings.TrimSpace(n); n != "1" {
		log.Printf("keeping commit messages: found %s new commits instead of 1", n)
		return nil
	}
	return run(ctx, "git", "commit", "--amend", "--quiet", "--message", msg)
}

func appendEnvFlags(args []string, names ...string) []string {
	for _, name := range names {
		if _, ok := os.LookupEnv(name); ok {
			args = append(args, "--env", name)
		}
	}
	return args
}

// pushPR pushes the current branch and describes its PR with msg, which may be empty.
func pushPR(ctx context.Context, msg string) error {
	body := prNote
	if msg != "" {
		body = msg + "\n" + prNote
	}
	if err := run(ctx, "git", "push"); err != nil {
		return err
	}
	draft, err := output(ctx, "gh", "pr", "view", "--json", "isDraft", "--jq", ".isDraft")
	if err == nil {
		if strings.TrimSpace(draft) == "true" {
			if err := run(ctx, "gh", "pr", "ready"); err != nil {
				return err
			}
		}
		return run(ctx, "gh", "pr", "edit", "--title", title, "--body", body)
	}
	if createErr := run(ctx, "gh", "pr", "create", "--title", title, "--body", body); createErr != nil {
		return errors.Join(fmt.Errorf("checking current branch PR: %w", err), createErr)
	}
	return nil
}

func run(ctx context.Context, name string, args ...string) error {
	cmd := exec.CommandContext(ctx, name, args...)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	cmd.Stdin = os.Stdin
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("%s %s: %w", name, strings.Join(args, " "), err)
	}
	return nil
}

func output(ctx context.Context, name string, args ...string) (string, error) {
	cmd := exec.CommandContext(ctx, name, args...)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		msg := strings.TrimSpace(stderr.String())
		if msg != "" {
			return "", fmt.Errorf("%s %s: %w: %s", name, strings.Join(args, " "), err, msg)
		}
		return "", fmt.Errorf("%s %s: %w", name, strings.Join(args, " "), err)
	}
	return stdout.String(), nil
}
