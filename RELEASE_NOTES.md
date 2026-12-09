# Pending genai release notes

- cohere, groq, ollama: `Client.Transcribe(ctx, audio genai.Doc, language)`
  returns the text spoken in one complete audio file, with the client's model.
  The method has the same signature on each provider and trims surrounding
  whitespace from the text. `audio.Src` is uploaded under the document's
  filename. groq sends `audio.URL` for the service to fetch; cohere and ollama
  return `base.ErrNotSupported` for a URL.
  `language` is a BCP 47 tag; empty or `und` detects the language. A malformed
  tag, or one whose base language the service does not accept, returns
  `base.ErrNotSupported` before the upload. cohere and groq send the canonical
  base language as the service's code (groq: `fil` as `tl`, `nb` as `no`);
  ollama sends the base language and its server validates the name.
- cohere: `Client.TranscribeRaw` exposes `POST /v2/audio/transcriptions` for
  `cohere-transcribe-2.0` and `cohere-transcribe-2.0-nano`, which accept flac,
  mp3, mpeg, mpga, ogg and wav files up to 25 MB in ar, de, el, en, es, fr,
  it, ja, ko, nl, pl, pt, vi and zh.
- groq: `Transcribe` accepts the 100 languages Whisper supports.
- httprecord: playback matches a multipart request whose boundary differs from
  the recording's. Multipart uploads in groq, ollama and the OpenAI-compatible
  providers' file and batch APIs now use a random boundary.
- Breaking: anthropic `ProviderOptionMultipartBoundary` is removed; httprecord
  playback no longer needs a fixed boundary. To upgrade, drop the option.
- Breaking: groq and ollama `Client.TranscriptionRaw` is renamed
  `Client.TranscribeRaw`, with the same parameters. To upgrade, rename the
  calls.
