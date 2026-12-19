#!/usr/bin/env python3
# Copyright 2026 Marc-Antoine Ruel. All rights reserved.
# Use of this source code is governed under the Apache License, Version 2.0
# that can be found in the LICENSE file.

"""Lint git-tracked test recordings for credentials and account identifiers."""

import re
import subprocess
import sys

# Headers httprecord strips from recordings (httprecord.go trimResponseHeaders).
# A recording that still holds one predates the stripping or bypassed it.
SENSITIVE_HEADERS = (
    "Anthropic-Organization-Id",
    "Authorization",
    "Chatgpt-Account-Id",
    "Openai-Organization",
    "Openai-Project",
    "Set-Cookie",
    "X-Api-Key",
    "X-Goog-Api-Key",
    "X-Key",
)
_NAMES = "|".join(map(re.escape, SENSITIVE_HEADERS))
# A YAML cassette key, or a JSON member in an ndjson fixture.
HEADER = re.compile(rf'(?im)^[ \t]*(?:{_NAMES})[ \t]*:|"(?:{_NAMES})"[ \t]*:')
# Credential and account identifier values, whatever field holds them.
VALUE = re.compile(
    r"(?<![A-Za-z0-9_+/-])(?:"
    r"sk-(?:proj-|ant-|svcacct-)?[A-Za-z0-9_-]{20,}"  # OpenAI and Anthropic API keys
    r"|AIza[0-9A-Za-z_-]{35}"  # Google API keys
    r"|Bearer [A-Za-z0-9._~+/-]{20,}"  # bearer tokens
    r"|user-[A-Za-z0-9]{24}"  # OpenAI account user IDs
    r"|live:project:[0-9a-f]{8,}"  # OpenAI project-derived prompt cache keys
    r")"
)


def findings(text: str) -> list[str]:
    """Return each sensitive header or value in text, truncated for display."""
    out = [m.group(0).strip() for m in HEADER.finditer(text)]
    out.extend(m.group(0)[:12] + "…" for m in VALUE.finditer(text))
    return out


def recordings() -> list[str]:
    """Return tracked files under a testdata directory."""
    raw = subprocess.check_output(("git", "ls-files", "-z"), text=True)
    return [p for p in raw.split("\0") if p and "/testdata/" in "/" + p]


def main() -> int:
    """Report recordings that hold a credential or an account identifier."""
    bad = 0
    for path in recordings():
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                text = f.read()
        except (FileNotFoundError, IsADirectoryError):
            continue
        for found in findings(text):
            print(f"{path}: {found}", file=sys.stderr)
            bad += 1
    if bad:
        print("Remove these values from the recordings and fix the recorder that wrote them.", file=sys.stderr)
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
