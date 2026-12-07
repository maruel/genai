// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Shared OpenAI-compatible client operations and DTOs.

package openaibase

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/bb"
)

// UndatedModelID removes a valid YYYY-MM-DD snapshot suffix from a model ID.
func UndatedModelID(id string) string {
	if len(id) > 11 && id[len(id)-11] == '-' {
		if _, err := time.Parse("2006-01-02", id[len(id)-10:]); err == nil {
			return id[:len(id)-11]
		}
	}
	return id
}

func textModelRank(id string, cheap, good bool) int {
	if !strings.HasPrefix(id, "gpt") {
		return 0
	}
	if cheap {
		if strings.HasSuffix(id, "-luna") {
			return 2
		}
		if strings.HasSuffix(id, "-nano") {
			return 1
		}
		return 0
	}
	if good {
		if strings.HasSuffix(id, "-terra") {
			return 3
		}
		if strings.HasSuffix(id, "-sol") {
			return 2
		}
		if strings.HasSuffix(id, "-mini") {
			return 1
		}
		return 0
	}
	if strings.HasSuffix(id, "-astra") {
		return 3
	}
	if strings.HasSuffix(id, "-sol") {
		return 2
	}
	if !strings.Contains(id, "-luna") && !strings.Contains(id, "-terra") && !strings.Contains(id, "-nano") && !strings.Contains(id, "-mini") && !strings.Contains(id, "-pro") {
		return 1
	}
	return 0
}

// Client holds the shared state and methods common to both the OpenAI Chat Completion and Responses API
// providers.
//
// Both openaichat.Client and openairesponses.Client embed this struct and delegate shared operations to it.
type Client struct {
	// Impl is a pointer to the [base.ProviderBase] inside the provider-specific [base.Provider].
	Impl *base.ProviderBase[*ErrorResponse]
	// BaseURL is the base URL for the OpenAI API, e.g. "https://api.openai.com/v1".
	BaseURL string
	// PreloadedModels is an optional pre-supplied model list to avoid HTTP round-trips.
	PreloadedModels []genai.Model
}

// ListModels returns the list of available models.
func (c *Client) ListModels(ctx context.Context) ([]genai.Model, error) {
	if c.PreloadedModels != nil {
		return c.PreloadedModels, nil
	}
	// https://platform.openai.com/docs/api-reference/models/list
	var resp ModelsResponse
	if err := c.Impl.DoRequest(ctx, "GET", c.BaseURL+"/models", nil, &resp); err != nil {
		return nil, err
	}
	return resp.ToModels(), nil
}

// GenDoc generates an image document from a single message.
func (c *Client) GenDoc(ctx context.Context, msg *genai.Message, opts ...genai.GenOption) (genai.Result, error) {
	if err := base.CheckDuplicateGenOptions(opts); err != nil {
		return genai.Result{}, err
	}
	// https://platform.openai.com/docs/api-reference/images/create
	res := genai.Result{}
	if err := c.Impl.Validate(); err != nil {
		return res, err
	}
	req := ImageRequest{}
	if err := req.Init(msg, c.Impl.Model, opts...); err != nil {
		return res, err
	}
	u := c.BaseURL + "/images/generations"

	// TODO: Implement image edits (POST /v1/images/edits, multipart upload of up to 16 images + optional
	// mask/markup/input_fidelity when msg.Requests contains input image Docs; currently rejected by
	// ImageRequest.Init) and SSE image streaming (stream: true, image_generation.partial_image/.completed,
	// replacing base.SimulateStream in openaichat/client.go and openairesponses/client.go).
	// Reference: openai-go v4.3.0 image.go.

	resp := ImageResponse{}
	if err := c.Impl.DoRequest(ctx, "POST", u, &req, &resp); err != nil {
		return res, err
	}
	res.Usage.InputTokens = resp.Usage.InputTokens
	res.Usage.OutputTokens = resp.Usage.OutputTokens
	res.Usage.TotalTokens = resp.Usage.TotalTokens
	ext := "jpg"
	switch resp.OutputFormat {
	case "png", "webp", "gif", "svg":
		ext = resp.OutputFormat
	case "jpeg":
		ext = "jpg"
	}
	res.Replies = make([]genai.Reply, len(resp.Data))
	for i := range resp.Data {
		n := "content." + ext
		if len(resp.Data) > 1 {
			n = fmt.Sprintf("content%d.%s", i+1, ext)
		}
		if u := resp.Data[i].URL; u != "" {
			res.Replies[i].Doc = genai.Doc{Filename: n, URL: u}
		} else if d := resp.Data[i].B64JSON; len(d) != 0 {
			res.Replies[i].Doc = genai.Doc{Filename: n, Src: &bb.BytesBuffer{D: resp.Data[i].B64JSON}}
		} else {
			return res, errors.New("internal error")
		}
	}
	if err := res.Validate(); err != nil {
		return res, err
	}
	return res, nil
}

// FileAdd uploads a file. The TTL is one month.
//
// TODO: Generalize Files API and add shared Batch/Audio/platform helpers:
//   - FileAdd hardcodes purpose="batch" and omits expires_after; FilesListRaw omits cursor pagination
//     (after/limit/order/purpose); GET /v1/files/{id} metadata and chunked POST /v1/uploads (>512MB)
//     are not implemented (openai-go v4.3.0 file.go, upload.go).
//   - Move /v1/batches HTTP calls (POST/GET/cancel + GET /v1/batches listing) from openaichat/client.go
//     into openaibase so openaichat and openairesponses share them (openai-go v4.3.0 batch.go).
//   - Evaluate file-based Audio Transcription (POST /v1/audio/transcriptions, gpt-transcribe, diarization,
//     SSE streaming; note /audio/speech and /audio/translations are deprecated in v4.3.0) and
//     non-genai.Provider endpoints (Moderations /v1/moderations, Vector Stores /v1/vector_stores,
//     Audio Voices/Consents, GET/DELETE /v1/models/{model}).
func (c *Client) FileAdd(ctx context.Context, filename string, r io.ReadSeeker) (string, error) {
	// https://platform.openai.com/docs/api-reference/files/create
	buf := bytes.Buffer{}
	w := multipart.NewWriter(&buf)
	// We don't need this to be random, and setting it to be deterministic makes HTTP playback possible.
	_ = w.SetBoundary("80309819a837f26826233a299e185d0ccf3f559362092bd3278b8a045ee1")
	if err := w.WriteField("purpose", "batch"); err != nil {
		return "", err
	}
	part, err := w.CreateFormFile("file", filename)
	if err != nil {
		return "", err
	}
	if _, err = io.Copy(part, r); err != nil {
		return "", err
	}
	if err := w.Close(); err != nil {
		return "", err
	}
	u := c.BaseURL + "/files"
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, u, &buf)
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", w.FormDataContentType())
	resp, err := c.Impl.Client.Do(req)
	if err != nil {
		if resp != nil {
			_ = resp.Body.Close()
		}
		return "", err
	}
	f := File{}
	err = c.Impl.DecodeResponse(resp, u, &f)
	return f.ID, err
}

// FileGet retrieves a file's contents.
func (c *Client) FileGet(ctx context.Context, id string) (io.ReadCloser, error) {
	// https://platform.openai.com/docs/api-reference/files/retrieve-contents
	u := c.BaseURL + "/files/" + url.PathEscape(id) + "/content"
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, http.NoBody)
	if err != nil {
		return nil, err
	}
	resp, err := c.Impl.Client.Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		return nil, c.Impl.DecodeError(u, resp)
	}
	return resp.Body, nil
}

// FileDel deletes a file.
func (c *Client) FileDel(ctx context.Context, id string) error {
	// https://platform.openai.com/docs/api-reference/files/delete
	u := c.BaseURL + "/files/" + url.PathEscape(id)
	out := FileDeleteResponse{}
	return c.Impl.DoRequest(ctx, "DELETE", u, nil, &out)
}

// FilesListRaw lists files.
func (c *Client) FilesListRaw(ctx context.Context) ([]File, error) {
	// TODO: Pagination. It defaults at 10000 items per page.
	resp := FileListResponse{}
	err := c.Impl.DoRequest(ctx, "GET", c.BaseURL+"/files", nil, &resp)
	return resp.Data, err
}

// DetectModelModalities tries its best to figure out the modality of a model.
//
// We may want to make this function overridable in the future by the client since this is going to break one
// day or another.
func (c *Client) DetectModelModalities(ctx context.Context, model string) (genai.Modalities, error) {
	_ = ctx
	// Damn you OpenAI! This is super fragile.
	// TODO: Fill out the scoreboard from https://platform.openai.com/docs/models then use that. This is sad
	// because ListModels is useless. See
	// https://discord.com/channels/974519864045756446/1070006915414900886/threads/1408629226864775265 for the
	// author's feature request.
	if strings.HasPrefix(model, "dall") || strings.Contains(model, "image") {
		return genai.Modalities{genai.ModalityImage}, nil
	} else if strings.Contains(model, "audio") {
		return genai.Modalities{genai.ModalityAudio, genai.ModalityText}, nil
	}
	return genai.Modalities{genai.ModalityText}, nil
}

// SelectBestTextModel selects the most appropriate model based on the preference (cheap, good, or SOTA).
func (c *Client) SelectBestTextModel(ctx context.Context, preference string) (string, error) {
	mdls, err := c.ListModels(ctx)
	if err != nil {
		return "", fmt.Errorf("failed to automatically select the model: %w", err)
	}
	cheap := preference == string(genai.ModelCheap)
	good := preference == string(genai.ModelGood) || preference == ""
	selectedModel := ""
	selectedRank := 0
	var created base.TimeS
	for _, mdl := range mdls {
		m := mdl.(*Model) //nolint:forcetypeassert // ListModels constructs only provider Model values.
		// Do not select the specialized models automatically.
		if strings.Contains(m.ID, "audio") || strings.Contains(m.ID, "codex") || strings.Contains(m.ID, "deep") || strings.Contains(m.ID, "image") || strings.Contains(m.ID, "live") || strings.Contains(m.ID, "realtime") || strings.Contains(m.ID, "search") || strings.Contains(m.ID, "transcribe") {
			continue
		}
		// The o family of models is not usable with completion API.
		if strings.HasPrefix(m.ID, "o") {
			continue
		}
		// Prefer undated aliases (e.g. "gpt-5.5") over dated versions
		// (e.g. "gpt-5.5-2026-04-23").
		if UndatedModelID(m.ID) != m.ID {
			continue
		}
		rank := textModelRank(m.ID, cheap, good)
		if rank == 0 {
			continue
		}
		better := m.Created > created || m.Created == created && rank > selectedRank
		// SOTA and Good prefer their model family over newer fallback families.
		if !cheap && rank != selectedRank {
			better = rank > selectedRank
		}
		if selectedModel == "" || better {
			created = m.Created
			selectedRank = rank
			selectedModel = m.ID
		}
	}
	if selectedModel == "" {
		return "", errors.New("failed to find a model automatically")
	}
	return selectedModel, nil
}

// SelectBestImageModel selects the most appropriate image model based on the preference (cheap, good, or SOTA).
func (c *Client) SelectBestImageModel(ctx context.Context, preference string) (string, error) {
	mdls, err := c.ListModels(ctx)
	if err != nil {
		return "", fmt.Errorf("failed to automatically select the model: %w", err)
	}
	cheap := preference == string(genai.ModelCheap)
	selectedModel := ""
	var created base.TimeS
	for _, mdl := range mdls {
		m := mdl.(*Model) //nolint:forcetypeassert // ListModels constructs only provider Model values.
		// OpenAI doesn't report much for each model. :(
		if !isImageModelMatch(m.ID, cheap) {
			continue
		}
		// Prefer undated aliases (e.g. "gpt-image-2") over dated
		// versions (e.g. "gpt-image-2-2026-04-21").
		if UndatedModelID(m.ID) != m.ID {
			continue
		}
		if selectedModel == "" || m.Created > created {
			created = m.Created
			selectedModel = m.ID
		}
	}
	if selectedModel == "" {
		return "", errors.New("failed to find a model automatically")
	}
	return selectedModel, nil
}

// SelectBestVideoModel selects the most appropriate video model based on the preference (cheap, good, or SOTA).
//
// Video models are identified by the "sora-" prefix.
//
// TODO: Remove dead Sora video routing. The Sora API shut down Sept 24, 2026 and was removed in
// openai-go v4.0.0 (docs/MIGRATION_4.0.0.md); openaichat/client.go and openairesponses/client.go
// currently route IsVideo() to GenDoc (/v1/images/generations).
func (c *Client) SelectBestVideoModel(ctx context.Context, preference string) (string, error) {
	mdls, err := c.ListModels(ctx)
	if err != nil {
		return "", fmt.Errorf("failed to automatically select the model: %w", err)
	}
	cheap := preference == string(genai.ModelCheap)
	good := preference == string(genai.ModelGood) || preference == ""
	selectedModel := ""
	for _, mdl := range mdls {
		m := mdl.(*Model) //nolint:forcetypeassert // ListModels constructs only provider Model values.
		// Only consider models starting with "sora-"
		if !strings.HasPrefix(m.ID, "sora-") {
			continue
		}
		// Determine if model is pro based on name
		isPro := strings.Contains(m.ID, "pro")
		var matches bool
		switch {
		case cheap:
			matches = !isPro
		case good:
			matches = !isPro
		default:
			matches = isPro
		}
		if !matches {
			continue
		}
		// Select the best available model, preferring newer versions lexicographically
		if selectedModel == "" || m.ID > selectedModel {
			selectedModel = m.ID
		}
	}
	if selectedModel == "" {
		return "", errors.New("failed to find a video model automatically")
	}
	return selectedModel, nil
}

// IsAudio returns true if the output modality is audio.
func (c *Client) IsAudio() bool {
	return slices.Contains(c.Impl.OutputModalities, genai.ModalityAudio)
}

// IsImage returns true if the output modality is image.
func (c *Client) IsImage() bool {
	return slices.Contains(c.Impl.OutputModalities, genai.ModalityImage)
}

// IsVideo returns true if the output modality is video.
func (c *Client) IsVideo() bool {
	return slices.Contains(c.Impl.OutputModalities, genai.ModalityVideo)
}

func isImageModelMatch(id string, cheap bool) bool {
	if !strings.HasPrefix(id, "gpt-image") {
		return false
	}
	isMini := strings.HasSuffix(id, "-mini")
	if cheap {
		return isMini
	}
	return !isMini
}

// ProcessHeaders extracts rate limit information from OpenAI HTTP response headers.
func ProcessHeaders(h http.Header) []genai.RateLimit {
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

// Embed embeds a text batch with the configured OpenAI model.
// Document inputs and Dimensions rejected as an unsupported parameter return
// [base.ErrNotSupported].
func (c *Client) Embed(ctx context.Context, in *genai.EmbeddingRequest) (*genai.EmbeddingResponse, error) {
	if in == nil {
		return nil, errors.New("embedding request is required")
	}
	if err := in.Validate(); err != nil {
		return nil, err
	}
	texts := make([]string, len(in.Inputs))
	for i := range in.Inputs {
		if !in.Inputs[i].Doc.IsZero() {
			return nil, fmt.Errorf("embedding input #%d: %w", i, &base.ErrNotSupported{Options: []string{"Request.Doc"}})
		}
		texts[i] = in.Inputs[i].Text
	}
	req := EmbeddingRequest{Model: c.Impl.Model, Input: EmbeddingInput{Texts: texts}, Dimensions: int64(in.Dimensions)}
	var raw EmbeddingResponse
	if err := c.EmbedRaw(ctx, &req, &raw); err != nil {
		if e, ok := errors.AsType[*ErrorResponse](err); ok && in.Dimensions != 0 && e.ErrorVal.Code == "unsupported_parameter" && strings.EqualFold(e.ErrorVal.Param, "dimensions") {
			return nil, fmt.Errorf("embedding dimensions: %w", &base.ErrNotSupported{Options: []string{"EmbeddingRequest.Dimensions"}})
		}
		return nil, err
	}
	out := &genai.EmbeddingResponse{Embeddings: make([][]float32, len(in.Inputs)), Usage: genai.Usage{InputTokens: raw.Usage.PromptTokens, TotalTokens: raw.Usage.TotalTokens}}
	for i := range raw.Data {
		e := &raw.Data[i]
		if e.Index < 0 || e.Index >= int64(len(out.Embeddings)) || out.Embeddings[e.Index] != nil {
			return nil, &internal.BadError{Err: fmt.Errorf("invalid embedding index %d", e.Index)}
		}
		out.Embeddings[e.Index] = e.Embedding
	}
	if len(raw.Data) != len(in.Inputs) {
		return nil, &internal.BadError{Err: fmt.Errorf("got %d embedding results for %d inputs", len(raw.Data), len(in.Inputs))}
	}
	if err := out.Validate(); err != nil {
		return nil, &internal.BadError{Err: fmt.Errorf("invalid embedding response: %w", err)}
	}
	if in.Dimensions != 0 && len(out.Embeddings[0]) != in.Dimensions {
		return nil, &internal.BadError{Err: fmt.Errorf("got %d embedding dimensions, want %d", len(out.Embeddings[0]), in.Dimensions)}
	}
	return out, nil
}

// EmbedRaw exposes the native OpenAI /v1/embeddings endpoint.
// The request specifies its own model independently of generation configuration.
func (c *Client) EmbedRaw(ctx context.Context, in *EmbeddingRequest, out *EmbeddingResponse) error {
	if in == nil || out == nil {
		return errors.New("embedding request and response are required")
	}
	if err := in.Validate(); err != nil {
		return err
	}
	req := embeddingRequest{EmbeddingRequest: *in, EncodingFormat: "base64"}
	if err := c.Impl.DoRequest(ctx, http.MethodPost, c.BaseURL+"/embeddings", &req, out); err != nil {
		*out = EmbeddingResponse{}
		return err
	}
	return nil
}
