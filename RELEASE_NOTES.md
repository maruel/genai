# Pending genai release notes

- llamacpp, openaichat, openairesponses: `ConnectRealtime` accepts
  `genai.IncludeReasoning` and returns no reasoning, as the option documents
  for providers without reasoning output. It failed with
  `*base.ErrNotSupported`.
- Breaking: `base.ErrNotSupported.Options` names each rejected option, input or
  argument by its Go identifier without the package, as `GenOptionText.Seed`
  already did: realtime and transcription errors report names such as
  `RealtimeOptionAudio.InputFormat`, `RealtimeInputContent.Commit`,
  `RealtimeCancel`, `RealtimeUpdate.Voice`, `Doc.URL` and
  `Transcribe.language` instead of prose such as `input sample rate`, or
  package-qualified types such as `genai.ReasoningOutput`. Audio and video
  documents rejected by claudecode, openaichat and openairesponses report
  `Request.Doc`. Options is empty when the provider, model or server lacks the
  whole capability: alibaba realtime in US (Virginia) or with another model,
  mistral realtime without `RealtimeOptionTranscription`, and llama.cpp
  embeddings with `--pooling none`. Update code that matches the old strings.
- alibaba `ConnectRealtime` and openaichat generation accept
  `genai.IncludeReasoning` and return no reasoning. alibaba realtime failed
  with `*base.ErrNotSupported`; openaichat reported `IncludeReasoning` as an
  unsupported option.
