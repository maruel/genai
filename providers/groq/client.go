// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Groq client: chat completions, streaming, Whisper transcription uploads, rate-limit headers

// Package groq implements a client for the Groq API.
//
// It is described at https://console.groq.com/docs/api-reference
package groq

import (
	"bytes"
	"context"
	_ "embed"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"iter"
	"mime/multipart"
	"net/http"
	"os"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/maruel/roundtrippers"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/transcribe"
	"github.com/maruel/genai/scoreboard"
)

//go:embed scoreboard.json
var scoreboardJSON []byte

// Scoreboard for Groq.
func Scoreboard() scoreboard.Score {
	var s scoreboard.Score
	if err := json.Unmarshal(scoreboardJSON, &s, json.RejectUnknownMembers(true)); err != nil {
		panic(fmt.Errorf("failed to unmarshal scoreboard.json: %w", err))
	}
	return s
}

// GenOption is the Groq-specific options.
type GenOption struct {
	// ServiceTier specify the priority.
	ServiceTier ServiceTier
}

// Validate checks for invalid fields.
func (o *GenOption) Validate() error {
	return o.ServiceTier.Validate()
}

//

// Client implements [genai.Provider].
type Client struct {
	base.NotImplemented

	impl base.Provider[*ErrorResponse, *ChatRequest, *ChatResponse, ChatStreamChunkResponse]
}

// New creates a new client to talk to the Groq platform API.
//
// If opts.APIKey is not provided, it tries to load it from the GROQ_API_KEY environment variable.
// If none is found, it will still return a client coupled with an [base.ErrAPIKeyRequired] error.
// Get your API key at https://console.groq.com/keys
//
// To use multiple models, create multiple clients.
// Use one of the model from https://console.groq.com/dashboard/limits or https://console.groq.com/docs/models
//
// Tool use requires the use of a model that supports it.
// https://console.groq.com/docs/tool-use
func New(ctx context.Context, opts ...genai.ProviderOption) (*Client, error) {
	var apiKey, model string
	var modalities genai.Modalities
	var preloadedModels []genai.Model
	var wrapper func(http.RoundTripper) http.RoundTripper
	if err := base.CheckDuplicateProviderOptions(opts); err != nil {
		return nil, err
	}
	for _, opt := range opts {
		if err := opt.Validate(); err != nil {
			return nil, err
		}
		switch v := opt.(type) {
		case genai.ProviderOptionAPIKey:
			apiKey = string(v)
		case genai.ProviderOptionModel:
			model = string(v)
		case genai.ProviderOptionModalities:
			modalities = genai.Modalities(v)
		case genai.ProviderOptionPreloadedModels:
			preloadedModels = []genai.Model(v)
		case genai.ProviderOptionBare:
			// No agent harness to strip.
		case genai.ProviderOptionTransportWrapper:
			wrapper = v
		default:
			return nil, fmt.Errorf("unsupported option type %T", opt)
		}
	}
	const apiKeyURL = "https://console.groq.com/keys"
	var err error
	if apiKey == "" {
		if apiKey = os.Getenv("GROQ_API_KEY"); apiKey == "" {
			err = &base.ErrAPIKeyRequired{EnvVar: "GROQ_API_KEY", URL: apiKeyURL}
		}
	}
	mod := genai.Modalities{genai.ModalityText}
	if len(modalities) != 0 && !slices.Equal(modalities, mod) {
		return nil, fmt.Errorf("unexpected option Modalities %s, only text is supported", modalities)
	}
	t := base.DefaultTransport
	if wrapper != nil {
		t = wrapper(t)
	}
	c := &Client{
		impl: base.Provider[*ErrorResponse, *ChatRequest, *ChatResponse, ChatStreamChunkResponse]{
			GenSyncURL:      "https://api.groq.com/openai/v1/chat/completions",
			ProcessStream:   ProcessStream,
			PreloadedModels: preloadedModels,
			ProcessHeaders:  processHeaders,
			ProviderBase: base.ProviderBase[*ErrorResponse]{
				APIKeyURL: apiKeyURL,
				Lenient:   internal.BeLenient,
				Client: http.Client{
					Transport: &roundtrippers.Header{
						Header:    http.Header{"Authorization": {"Bearer " + apiKey}},
						Transport: &roundtrippers.RequestID{Transport: t},
					},
				},
			},
		},
	}
	if err == nil {
		switch model {
		case "":
		case string(genai.ModelCheap), string(genai.ModelGood), string(genai.ModelSOTA):
			if c.impl.Model, err = c.selectBestTextModel(ctx, model); err != nil {
				return nil, err
			}
			c.impl.OutputModalities = mod
		default:
			c.impl.Model = model
			c.impl.OutputModalities = mod
		}
	}
	return c, err
}

// Close implements [io.Closer]. It currently does nothing.
func (c *Client) Close() error {
	return nil
}

// Name implements [genai.Provider].
//
// It returns the name of the provider.
func (c *Client) Name() string {
	return "groq"
}

// ModelID implements [genai.Provider].
//
// It returns the selected model ID.
func (c *Client) ModelID() string {
	return c.impl.Model
}

// OutputModalities implements [genai.Provider].
//
// It returns the output modalities, i.e. what kind of output the model will generate (text, audio, image,
// video, etc).
func (c *Client) OutputModalities() genai.Modalities {
	return c.impl.OutputModalities
}

// Scoreboard implements [genai.Provider].
func (c *Client) Scoreboard() scoreboard.Score {
	return Scoreboard()
}

// HTTPClient returns the HTTP client to fetch results (e.g. videos) generated by the provider.
func (c *Client) HTTPClient() *http.Client {
	return &c.impl.Client
}

// GenSync implements [genai.Provider].
func (c *Client) GenSync(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (genai.Result, error) {
	return c.impl.GenSync(ctx, msgs, opts...)
}

// GenSyncRaw provides access to the raw API.
func (c *Client) GenSyncRaw(ctx context.Context, in *ChatRequest, out *ChatResponse) error {
	return c.impl.GenSyncRaw(ctx, in, out)
}

// GenStream implements [genai.Provider].
func (c *Client) GenStream(ctx context.Context, msgs genai.Messages, opts ...genai.GenOption) (replies iter.Seq[genai.Reply], finish func() (genai.Result, error)) {
	return c.impl.GenStream(ctx, msgs, opts...)
}

// GenStreamRaw provides access to the raw API.
func (c *Client) GenStreamRaw(ctx context.Context, in *ChatRequest) (events iter.Seq[ChatStreamChunkResponse], finish func() error) {
	return c.impl.GenStreamRaw(ctx, in)
}

// Transcribe returns the text spoken in audio with the client's model, such as
// whisper-large-v3-turbo. audio.Src is one complete file of at most 25 MiB,
// read from its beginning and uploaded under the document's filename.
// audio.URL is sent for the service to fetch; it must not redirect. The
// returned text has surrounding whitespace trimmed.
//
// language is a BCP 47 tag whose base language is one of the 100 languages
// Whisper supports; another language returns [base.ErrNotSupported] before the
// upload. An empty or "und" language detects it.
func (c *Client) Transcribe(ctx context.Context, audio genai.Doc, language string) (string, error) {
	if audio.IsZero() {
		return "", errors.New("audio is required")
	}
	if err := audio.Validate(); err != nil {
		return "", fmt.Errorf("audio: %w", err)
	}
	in := TranscriptionRequest{Model: c.impl.Model, URL: audio.URL}
	if audio.Src != nil {
		in.File = audio.Src
		in.Filename = audio.GetFilename()
	}
	var err error
	if in.Language, err = transcribe.Language(language, transcriptionLanguages); err != nil {
		return "", err
	}
	var out TranscriptionResponse
	if err := c.TranscribeRaw(ctx, &in, &out); err != nil {
		return "", err
	}
	if out.Text == nil {
		return "", errors.New("groq transcription response has no text")
	}
	return strings.TrimSpace(*out.Text), nil
}

// TranscribeRaw performs a native file/URL transcription request and preserves
// JSON or verbose_json metadata. Uploads are limited to 25 MiB. File ownership and
// return waits for in-flight reads, including after cancellation. Retries rewind
// only after the preceding upload stops. The caller retains ownership of File.
func (c *Client) TranscribeRaw(ctx context.Context, in *TranscriptionRequest, out *TranscriptionResponse) (err error) {
	if in == nil || out == nil {
		return errors.New("transcription request and response are required")
	}
	*out = TranscriptionResponse{}
	defer func() {
		if err != nil {
			*out = TranscriptionResponse{}
		}
	}()
	if err := in.Validate(); err != nil {
		return err
	}
	format := in.ResponseFormat
	if format == "" {
		format = TranscriptionJSON
	}
	var b bytes.Buffer
	w := multipart.NewWriter(&b)
	if err := w.WriteField("model", in.Model); err != nil {
		return err
	}
	if err := w.WriteField("response_format", string(format)); err != nil {
		return err
	}
	var size int64
	if in.Language != "" {
		if err := w.WriteField("language", in.Language); err != nil {
			return err
		}
	}
	if in.Prompt != "" {
		if err := w.WriteField("prompt", in.Prompt); err != nil {
			return err
		}
	}
	if in.Temperature != nil {
		if err := w.WriteField("temperature", strconv.FormatFloat(*in.Temperature, 'g', -1, 64)); err != nil {
			return err
		}
	}
	for _, v := range in.TimestampGranularities {
		if err := w.WriteField("timestamp_granularities[]", string(v)); err != nil {
			return err
		}
	}
	if in.URL != "" {
		if err := w.WriteField("url", in.URL); err != nil {
			return err
		}
	} else {
		var err error
		size, err = in.File.Seek(0, io.SeekEnd)
		if err != nil {
			return fmt.Errorf("audio size: %w", err)
		}
		if size <= 0 || size > 25*1024*1024 {
			return errors.New("audio upload must contain 1..26214400 bytes")
		}
		if _, err := w.CreateFormFile("file", in.Filename); err != nil {
			return err
		}
	}
	head := b.Len()
	if err := w.Close(); err != nil {
		return err
	}
	body := func() (io.ReadCloser, error) {
		return io.NopCloser(bytes.NewReader(b.Bytes())), nil
	}
	if in.File != nil {
		upload := &transcriptionUpload{source: in.File, header: b.Bytes()[:head], footer: b.Bytes()[head:], size: size}
		body = upload.open
		defer upload.finish()
	}
	initial, err := body()
	if err != nil {
		return err
	}
	const endpoint = "https://api.groq.com/openai/v1/audio/transcriptions"
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, initial)
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", w.FormDataContentType())
	req.ContentLength = int64(b.Len()) + size
	// The retry transport can replay the upload by seeking its caller-owned
	// source instead of buffering a second copy of the complete audio file.
	req.GetBody = body
	resp, err := c.impl.Client.Do(req) //nolint:bodyclose // DecodeResponse closes the bounded response on every decode path.
	if err != nil {
		return err
	}
	// A transcription is bounded independently of the uploaded file. Preserve
	// the provider's typed errors and response headers through its usual decoder.
	limit := in.MaxResponseBytes
	if limit == 0 {
		limit = 1024 * 1024
	}
	resp.Body = http.MaxBytesReader(nil, resp.Body, limit)
	if err := c.impl.DecodeResponse(resp, endpoint, out); err != nil {
		return err
	}
	return nil
}

// ListModels implements [genai.Provider].
func (c *Client) ListModels(ctx context.Context) ([]genai.Model, error) {
	if c.impl.PreloadedModels != nil {
		return c.impl.PreloadedModels, nil
	}
	// https://console.groq.com/docs/api-reference#models-list
	var resp ModelsResponse
	if err := c.impl.DoRequest(ctx, "GET", "https://api.groq.com/openai/v1/models", nil, &resp); err != nil {
		return nil, err
	}
	return resp.ToModels(), nil
}

// selectBestTextModel selects the most appropriate model based on the preference (cheap, good, or SOTA).
//
// We may want to make this function overridable in the future by the client since this is going to break one
// day or another.
func (c *Client) selectBestTextModel(ctx context.Context, preference string) (string, error) {
	mdls, err := c.ListModels(ctx)
	if err != nil {
		return "", fmt.Errorf("failed to automatically select the model: %w", err)
	}
	cheap := preference == string(genai.ModelCheap)
	good := preference == string(genai.ModelGood) || preference == ""
	selectedModel := ""
	var date base.TimeS
	nb := regexp.MustCompile(`(\d+)`)
	for _, mdl := range mdls {
		m, ok := mdl.(*Model)
		if !ok {
			return "", fmt.Errorf("unexpected model type %T", mdl)
		}
		// Skip non-general-purpose models.
		if strings.Contains(m.ID, "safeguard") {
			continue
		}
		// This is meh.
		switch {
		case cheap:
			if strings.HasPrefix(m.ID, "openai/") {
				if selectedModel != "" {
					m1 := nb.FindStringSubmatch(m.ID)
					m2 := nb.FindStringSubmatch(selectedModel)
					i1, _ := strconv.Atoi(m1[1])
					i2, _ := strconv.Atoi(m2[1])
					if i1 > i2 {
						continue
					}
				}
				selectedModel = m.ID
			}
		case good:
			if strings.Contains(m.ID, "openai/") {
				if selectedModel != "" {
					m1 := nb.FindStringSubmatch(m.ID)
					m2 := nb.FindStringSubmatch(selectedModel)
					i1, _ := strconv.Atoi(m1[1])
					i2, _ := strconv.Atoi(m2[1])
					if i1 < i2 {
						continue
					}
				}
				selectedModel = m.ID
			}
		default:
			if strings.HasPrefix(m.ID, "qwen/") && (selectedModel == "" || m.Created > date) {
				selectedModel = m.ID
				date = m.Created
			}
		}
	}
	if selectedModel == "" {
		return "", errors.New("failed to find a model automatically")
	}
	return selectedModel, nil
}

// ProcessStream converts the raw packets from the streaming API into Reply fragments.
func ProcessStream(chunks iter.Seq[ChatStreamChunkResponse]) (replies iter.Seq[genai.Reply], finish func() (genai.Usage, [][]genai.Logprob, error)) {
	var finalErr error
	u := genai.Usage{}

	return func(yield func(genai.Reply) bool) {
			for pkt := range chunks {
				if len(pkt.Choices) != 1 {
					continue
				}
				if pkt.Xgroq.Usage.TotalTokens != 0 {
					pkt.Xgroq.Usage.To(&u)
					u.FinishReason = pkt.Choices[0].FinishReason.ToFinishReason()
				}
				switch role := pkt.Choices[0].Delta.Role; role {
				case "assistant", "":
				default:
					finalErr = &internal.BadError{Err: fmt.Errorf("unexpected role %q", role)}
					return
				}
				if s := pkt.Choices[0].Delta.Reasoning; s != "" {
					if !yield(genai.Reply{Reasoning: s}) {
						return
					}
				}
				for _, c := range pkt.Choices[0].Delta.Content {
					switch c.Type {
					case ContentText:
						if !yield(genai.Reply{Text: c.Text}) {
							return
						}
					case ContentImageURL:
						finalErr = &internal.BadError{Err: fmt.Errorf("implement content type %q", c.Type)}
						return
					default:
						finalErr = &internal.BadError{Err: fmt.Errorf("implement content type %q", c.Type)}
						return
					}
				}
				for _, t := range pkt.Choices[0].Delta.ToolCalls {
					f := genai.Reply{}
					t.To(&f.ToolCall)
					if !yield(f) {
						return
					}
				}
				for _, t := range pkt.Choices[0].Delta.ExecutedTools {
					// Investigate merging with Message.To.
					// If Name is empty, use Type instead
					toolName := t.Name
					if toolName == "" {
						toolName = t.Type
					}
					switch toolName {
					case "browser.search", "search":
						args := BrowserSearchArguments{}
						if err := json.Unmarshal([]byte(t.Arguments), &args, json.RejectUnknownMembers(true)); err != nil {
							finalErr = &internal.BadError{
								Err: fmt.Errorf("failed to unmarshal arguments for executed tool %q: %w", toolName, err),
							}
							return
						}
						f := genai.Reply{}
						f.Citation.Sources = make([]genai.CitationSource, 0, len(t.SearchResults.Results)+1)
						f.Citation.Sources = append(f.Citation.Sources, genai.CitationSource{
							Type:    genai.CitationWebQuery,
							Snippet: args.Query,
						})
						for _, r := range t.SearchResults.Results {
							f.Citation.Sources = append(f.Citation.Sources, genai.CitationSource{
								Type: genai.CitationWeb, Title: r.Title, URL: r.URL, Snippet: r.Content,
							})
						}
						if !yield(f) {
							return
						}
					case "browser.open", "browser.find", "visit":
						// Ignore, it's really useless.
					case "python":
						// Ignore python execution tool results from model reasoning
					default:
						finalErr = &internal.BadError{Err: fmt.Errorf("implement executed tool %q", toolName)}
						return
					}
				}
			}
		}, func() (genai.Usage, [][]genai.Logprob, error) {
			return u, nil, finalErr
		}
}

func processHeaders(h http.Header) []genai.RateLimit {
	var limits []genai.RateLimit
	requestsLimit, _ := strconv.ParseInt(h.Get("X-Ratelimit-Limit-Requests"), 10, 64)
	requestsRemaining, _ := strconv.ParseInt(h.Get("X-Ratelimit-Remaining-Requests"), 10, 64)
	requestsReset, _ := time.ParseDuration(h.Get("X-Ratelimit-Reset-Requests"))

	tokensLimit, _ := strconv.ParseInt(h.Get("X-Ratelimit-Limit-Tokens"), 10, 64)
	tokensRemaining, _ := strconv.ParseInt(h.Get("X-Ratelimit-Remaining-Tokens"), 10, 64)
	tokensReset, _ := time.ParseDuration(h.Get("X-Ratelimit-Reset-Tokens"))

	if requestsLimit > 0 {
		limits = append(limits, genai.RateLimit{
			Type:      genai.Requests,
			Period:    genai.PerOther,
			Limit:     requestsLimit,
			Remaining: requestsRemaining,
			Reset:     time.Now().Add(requestsReset).Round(10 * time.Millisecond),
		})
	}
	if tokensLimit > 0 {
		limits = append(limits, genai.RateLimit{
			Type:      genai.Tokens,
			Period:    genai.PerOther,
			Limit:     tokensLimit,
			Remaining: tokensRemaining,
			Reset:     time.Now().Add(tokensReset).Round(10 * time.Millisecond),
		})
	}
	return limits
}

var _ genai.Provider = &Client{}

// transcriptionLanguages maps the canonical base languages Whisper accepts, as
// listed by the service's invalid_language error, to the service's codes.
// x/text canonicalizes tl to fil; Whisper's Norwegian is no, which covers nb.
var transcriptionLanguages = map[string]string{
	"af": "af", "am": "am", "ar": "ar", "as": "as", "az": "az", "ba": "ba", "be": "be", "bg": "bg",
	"bn": "bn", "bo": "bo", "br": "br", "bs": "bs", "ca": "ca", "cs": "cs", "cy": "cy", "da": "da",
	"de": "de", "el": "el", "en": "en", "es": "es", "et": "et", "eu": "eu", "fa": "fa", "fi": "fi",
	"fil": "tl", "fo": "fo", "fr": "fr", "gl": "gl", "gu": "gu", "ha": "ha", "haw": "haw", "he": "he",
	"hi": "hi", "hr": "hr", "ht": "ht", "hu": "hu", "hy": "hy", "id": "id", "is": "is", "it": "it",
	"ja": "ja", "jv": "jv", "ka": "ka", "kk": "kk", "km": "km", "kn": "kn", "ko": "ko", "la": "la",
	"lb": "lb", "ln": "ln", "lo": "lo", "lt": "lt", "lv": "lv", "mg": "mg", "mi": "mi", "mk": "mk",
	"ml": "ml", "mn": "mn", "mr": "mr", "ms": "ms", "mt": "mt", "my": "my", "nb": "no", "ne": "ne",
	"nl": "nl", "nn": "nn", "no": "no", "oc": "oc", "pa": "pa", "pl": "pl", "ps": "ps", "pt": "pt",
	"ro": "ro", "ru": "ru", "sa": "sa", "sd": "sd", "si": "si", "sk": "sk", "sl": "sl", "sn": "sn",
	"so": "so", "sq": "sq", "sr": "sr", "su": "su", "sv": "sv", "sw": "sw", "ta": "ta", "te": "te",
	"tg": "tg", "th": "th", "tk": "tk", "tr": "tr", "tt": "tt", "uk": "uk", "ur": "ur", "uz": "uz",
	"vi": "vi", "yi": "yi", "yo": "yo", "yue": "yue", "zh": "zh",
}

// transcriptionUpload owns exclusive access to the caller's seekable source
// until TranscribeRaw returns. A transport may finish a response before its upload
// reader stops; retries and teardown must invalidate that reader and wait for
// any active Read before seeking or returning source ownership.
type transcriptionUpload struct {
	source         io.ReadSeeker
	header, footer []byte
	size           int64

	mu       sync.Mutex
	body     *transcriptionUploadBody
	finished bool
}

func (u *transcriptionUpload) open() (io.ReadCloser, error) {
	u.mu.Lock()
	defer u.mu.Unlock()
	if u.finished {
		return nil, io.ErrClosedPipe
	}
	if u.body != nil {
		_ = u.body.Close()
	}
	if _, err := u.source.Seek(0, io.SeekStart); err != nil {
		return nil, fmt.Errorf("seek audio: %w", err)
	}
	u.body = &transcriptionUploadBody{reader: io.MultiReader(bytes.NewReader(u.header), io.LimitReader(u.source, u.size), bytes.NewReader(u.footer))}
	return u.body, nil
}

func (u *transcriptionUpload) finish() {
	u.mu.Lock()
	defer u.mu.Unlock()
	u.finished = true
	if u.body != nil {
		_ = u.body.Close()
	}
}

type transcriptionUploadBody struct {
	reader io.Reader
	reads  sync.WaitGroup

	mu     sync.Mutex
	closed bool
}

func (b *transcriptionUploadBody) Read(p []byte) (int, error) {
	b.mu.Lock()
	if b.closed {
		b.mu.Unlock()
		return 0, io.ErrClosedPipe
	}
	b.reads.Add(1)
	b.mu.Unlock()
	defer b.reads.Done()
	return b.reader.Read(p)
}

func (b *transcriptionUploadBody) Close() error {
	b.mu.Lock()
	b.closed = true
	b.mu.Unlock()
	b.reads.Wait()
	return nil
}
