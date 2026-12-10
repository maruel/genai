# Pending genai release notes

- llamacpp, openaichat, openairesponses: `ConnectRealtime` accepts
  `genai.IncludeReasoning` and returns no reasoning, as the option documents
  for providers without reasoning output. It failed with
  `*base.ErrNotSupported`.
