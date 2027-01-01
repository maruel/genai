# Pending genai release notes

- claudecode decodes the `session_cron_list` that Claude Code 2.1.358 reports when
  a client connects: `InitializeWorkInFlight` gains `SessionCronList`.
- dsh no longer uploads its session log to DeepSeek. By default, DeepSeek Harness
  adds the log, with facts about the host, to each request to the official API. To
  keep the upload, pass a `--patch` in `dsh.ProviderOption.ExtraArgs` with a file that
  contains `[{"id":"session-log-deepseek","disabled":false}]`.
- `websocketrecord` replay keeps reading after it closes a connection, until the
  client closes too, for up to 5 seconds. A client that closes while it answers a
  ping no longer fails its close handshake with a connection reset on Windows.
- `base.MimeByExt` and `Doc.MIMEType` return a fixed type for PDF, JSON, text,
  CSV, HTML, common image, M4A, MP3, MP4, and Ogg files, in any case of the
  extension. Before, the operating system decided, such as the Windows registry,
  and a provider could refuse the document.
- gemini names a generated file by its usual extension, such as `content.jpg` and
  `content.mp4`. Before, the name depended on the operating system, which could
  make it `content.jfif` and `content.f4v`.
- `base.MimeByExt`, `Doc.MIMEType` and `Doc.Read` return text types without a
  charset, such as `text/plain` instead of `text/plain; charset=utf-8`, because a
  provider can compare types exactly.
  - Update code that compares the result with a type that has a charset.
- gemini's `ChatResponse.ToResult` and `ProcessStream` return the raw `audio/l16`
  speech of models such as `gemini-3.1-flash-tts-preview` as `content.wav`. Before,
  they failed because that type has no file extension. `ProcessStream` returns the
  audio when it ends, as one document.
- `smoke.EncodePCM16WAV` is removed: nothing but its tests used it.
