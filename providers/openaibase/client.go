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
	"iter"
	"mime/multipart"
	"net/http"
	"net/textproto"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/internal/bb"
	"github.com/maruel/genai/internal/realtime"
	"github.com/maruel/genai/internal/sse"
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
	var out ModelsResponse
	var cursors internal.PageCursors
	for {
		u := c.BaseURL + "/models"
		if cursors.Current.Param != "" {
			q := url.Values{}
			cursors.Current.Set(q)
			u += "?" + q.Encode()
		}
		var resp ModelsResponse
		if err := c.Impl.DoRequest(ctx, "GET", u, nil, &resp); err != nil {
			return nil, err
		}
		out.Data = append(out.Data, resp.Data...)
		if !resp.HasMore {
			return out.ToModels(), nil
		}
		if err := cursors.Add("after", resp.LastID); err != nil {
			return nil, fmt.Errorf("list OpenAI models: %w", err)
		}
	}
}

// GenDoc generates or edits an image document from a single message.
//
// When msg contains one or more input image [genai.Doc] items, the request is
// sent as multipart form data to /v1/images/edits; otherwise it is sent as JSON
// to /v1/images/generations.
func (c *Client) GenDoc(ctx context.Context, msg *genai.Message, opts ...genai.GenOption) (genai.Result, error) {
	if err := base.CheckDuplicateGenOptions(opts); err != nil {
		return genai.Result{}, err
	}
	// https://platform.openai.com/docs/api-reference/images/create
	// https://platform.openai.com/docs/api-reference/images/createEdit
	res := genai.Result{}
	if err := c.Impl.Validate(); err != nil {
		return res, err
	}
	req := ImageRequest{}
	images, err := req.initWithImages(msg, c.Impl.Model, opts...)
	if err != nil {
		return res, err
	}
	resp := ImageResponse{}
	if len(images) == 0 {
		u := c.BaseURL + "/images/generations"
		if err := c.Impl.DoRequest(ctx, http.MethodPost, u, &req, &resp); err != nil {
			return res, err
		}
	} else {
		u := c.BaseURL + "/images/edits"
		httpResp, err := c.doImageEditRequest(ctx, u, &req, images) //nolint:bodyclose // DecodeResponse closes Body.
		if err != nil {
			return res, err
		}
		if err := c.Impl.DecodeResponse(httpResp, u, &resp); err != nil {
			return res, err
		}
	}
	res.Usage.InputTokens = resp.Usage.InputTokens
	res.Usage.OutputTokens = resp.Usage.OutputTokens
	res.Usage.TotalTokens = resp.Usage.TotalTokens
	ext := imageFormatExt(resp.OutputFormat)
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

// GenDocStream streams image generation or edit events over Server-Sent Events.
//
// Partial preview images are yielded as [genai.Reply] documents as they arrive,
// followed by the final completed image. The final [genai.Result] returned by
// the finish function contains only the completed image(s) and token usage.
func (c *Client) GenDocStream(ctx context.Context, msg *genai.Message, opts ...genai.GenOption) (fragments iter.Seq[genai.Reply], finish func() (genai.Result, error)) {
	fail := func(err error) (iter.Seq[genai.Reply], func() (genai.Result, error)) {
		return func(func(genai.Reply) bool) {}, func() (genai.Result, error) { return genai.Result{}, err }
	}
	if err := base.CheckDuplicateGenOptions(opts); err != nil {
		return fail(err)
	}
	if err := c.Impl.Validate(); err != nil {
		return fail(err)
	}
	req := ImageRequest{}
	images, err := req.initWithImages(msg, c.Impl.Model, opts...)
	if err != nil {
		return fail(err)
	}
	req.Stream = true

	var u string
	var httpResp *http.Response
	if len(images) == 0 {
		u = c.BaseURL + "/images/generations"
		httpResp, err = c.Impl.JSONRequest(ctx, http.MethodPost, u, &req) //nolint:bodyclose // Body is closed when iteration ends or in finish.
	} else {
		u = c.BaseURL + "/images/edits"
		httpResp, err = c.doImageEditRequest(ctx, u, &req, images) //nolint:bodyclose // Body is closed when iteration ends or in finish.
	}
	if err != nil {
		return fail(&internal.BadError{Err: fmt.Errorf("failed to get server response: %w", err)})
	}
	if httpResp.StatusCode != http.StatusOK {
		return fail(c.Impl.DecodeError(u, httpResp))
	}

	var closed bool
	closeBody := func() error {
		if closed {
			return nil
		}
		closed = true
		return httpResp.Body.Close()
	}

	limits := ProcessHeaders(httpResp.Header)
	decoder := sse.NewJSONDecoder[ImageStreamEvent](sse.NewReader(httpResp.Body), &ErrorResponse{}, c.Impl.Lenient)
	res := genai.Result{}
	var finalErr error

	fnFragments := func(yield func(genai.Reply) bool) {
		defer func() { _ = closeBody() }()
		for {
			ev, err := decoder.Next()
			if errors.Is(err, io.EOF) {
				return
			}
			if err != nil {
				finalErr = err
				return
			}
			ext := imageFormatExt(ev.OutputFormat)
			switch ev.Type {
			case ImageStreamEventGenerationPartial, ImageStreamEventEditPartial:
				if len(ev.B64JSON) == 0 {
					finalErr = &internal.BadError{Err: errors.New("partial image event has empty b64_json")}
					return
				}
				r := genai.Reply{
					Doc: genai.Doc{
						Filename: fmt.Sprintf("partial_%d.%s", ev.PartialImageIndex, ext),
						Src:      &bb.BytesBuffer{D: ev.B64JSON},
					},
				}
				if err := r.Validate(); err != nil {
					finalErr = &internal.BadError{Err: err}
					return
				}
				if !yield(r) {
					return
				}
			case ImageStreamEventGenerationCompleted, ImageStreamEventEditCompleted:
				if len(ev.B64JSON) == 0 {
					finalErr = &internal.BadError{Err: errors.New("completed image event has empty b64_json")}
					return
				}
				name := "content." + ext
				if len(res.Replies) > 0 {
					if len(res.Replies) == 1 {
						res.Replies[0].Doc.Filename = "content1." + ext
					}
					name = fmt.Sprintf("content%d.%s", len(res.Replies)+1, ext)
				}
				r := genai.Reply{
					Doc: genai.Doc{
						Filename: name,
						Src:      &bb.BytesBuffer{D: ev.B64JSON},
					},
				}
				if err := r.Validate(); err != nil {
					finalErr = &internal.BadError{Err: err}
					return
				}
				res.Replies = append(res.Replies, r)
				res.Usage.InputTokens += ev.Usage.InputTokens
				res.Usage.OutputTokens += ev.Usage.OutputTokens
				res.Usage.TotalTokens += ev.Usage.TotalTokens
				if !yield(r) {
					return
				}
			default:
				if !c.Impl.Lenient {
					finalErr = &internal.BadError{Err: fmt.Errorf("unexpected image stream event type %q", ev.Type)}
					return
				}
			}
		}
	}
	fnFinish := func() (genai.Result, error) {
		if cerr := closeBody(); finalErr == nil {
			finalErr = cerr
		}
		if finalErr != nil {
			return res, finalErr
		}
		if len(res.Replies) == 0 {
			return res, errors.New("model sent no reply")
		}
		if err := res.Validate(); err != nil {
			return res, &internal.BadError{Err: err}
		}
		res.Usage.Limits = limits
		return res, nil
	}
	return fnFragments, fnFinish
}

// SupportsImageStream reports whether the configured image model and options
// support native SSE image streaming via [Client.GenDocStream].
//
// DALL-E models and GIF/SVG output formats do not support streaming.
func (c *Client) SupportsImageStream(opts ...genai.GenOption) bool {
	if strings.HasPrefix(c.Impl.Model, "dall-e") {
		return false
	}
	for _, opt := range opts {
		if v, ok := opt.(*GenOptionImage); ok {
			if v.OutputFormat == ImageOutputFormatGIF || v.OutputFormat == ImageOutputFormatSVG {
				return false
			}
		}
	}
	return true
}

// TODO: Evaluate file-based Audio Transcription (POST /v1/audio/transcriptions, gpt-transcribe, diarization,
// SSE streaming; note /audio/speech and /audio/translations are deprecated in v4.3.0) and
// non-genai.Provider endpoints (Moderations /v1/moderations, Vector Stores /v1/vector_stores,
// Audio Voices/Consents, GET/DELETE /v1/models/{model}).

// FileAdd uploads a file with configurable purpose and optional expiration policy.
// When opts is nil, Purpose defaults to [FilePurposeBatch].
func (c *Client) FileAdd(ctx context.Context, filename string, r io.ReadSeeker, opts *FileAddOptions) (*File, error) {
	// https://platform.openai.com/docs/api-reference/files/create
	purpose := FilePurposeBatch
	if opts != nil {
		if err := opts.Validate(); err != nil {
			return nil, err
		}
		if opts.Purpose != "" {
			purpose = opts.Purpose
		}
	}
	buf := bytes.Buffer{}
	w := multipart.NewWriter(&buf)
	if err := w.WriteField("purpose", string(purpose)); err != nil {
		return nil, err
	}
	if opts != nil && opts.ExpiresAfter != nil {
		anchor := opts.ExpiresAfter.Anchor
		if anchor == "" {
			anchor = "created_at"
		}
		if err := w.WriteField("expires_after[anchor]", anchor); err != nil {
			return nil, err
		}
		if err := w.WriteField("expires_after[seconds]", strconv.FormatInt(opts.ExpiresAfter.Seconds, 10)); err != nil {
			return nil, err
		}
	}
	part, err := w.CreateFormFile("file", filename)
	if err != nil {
		return nil, err
	}
	if _, err = io.Copy(part, r); err != nil {
		return nil, err
	}
	if err := w.Close(); err != nil {
		return nil, err
	}
	u := c.BaseURL + "/files"
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, u, &buf)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", w.FormDataContentType())
	resp, err := c.Impl.Client.Do(req) //nolint:bodyclose // DecodeResponse closes the body.
	if err != nil {
		return nil, err
	}
	f := &File{}
	if err := c.Impl.DecodeResponse(resp, u, f); err != nil {
		return nil, err
	}
	return f, nil
}

// FileGetMeta retrieves a file's metadata via GET /v1/files/{id}.
func (c *Client) FileGetMeta(ctx context.Context, id string) (*File, error) {
	// https://platform.openai.com/docs/api-reference/files/retrieve
	if id == "" {
		return nil, errors.New("file ID is required")
	}
	out := &File{}
	u := c.BaseURL + "/files/" + url.PathEscape(id)
	if err := c.Impl.DoRequest(ctx, http.MethodGet, u, nil, out); err != nil {
		return nil, err
	}
	return out, nil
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

// FilesList lists files with optional cursor pagination and filtering via GET /v1/files.
func (c *Client) FilesList(ctx context.Context, opts *FilesListOptions) (*FileListResponse, error) {
	// https://platform.openai.com/docs/api-reference/files/list
	u := c.BaseURL + "/files"
	if opts != nil {
		if err := opts.Validate(); err != nil {
			return nil, err
		}
		q := url.Values{}
		if opts.After != "" {
			q.Set("after", opts.After)
		}
		if opts.Limit > 0 {
			q.Set("limit", strconv.FormatInt(opts.Limit, 10))
		}
		if opts.Order != "" {
			q.Set("order", string(opts.Order))
		}
		if opts.Purpose != "" {
			q.Set("purpose", string(opts.Purpose))
		}
		if len(q) != 0 {
			u += "?" + q.Encode()
		}
	}
	resp := &FileListResponse{}
	if err := c.Impl.DoRequest(ctx, http.MethodGet, u, nil, resp); err != nil {
		return nil, err
	}
	return resp, nil
}

// UploadCreate creates a chunked upload session via POST /v1/uploads.
func (c *Client) UploadCreate(ctx context.Context, req *UploadCreateRequest) (*Upload, error) {
	// https://platform.openai.com/docs/api-reference/uploads/create
	if req == nil {
		return nil, errors.New("upload create request is required")
	}
	if err := req.Validate(); err != nil {
		return nil, err
	}
	wireReq := *req
	if wireReq.ExpiresAfter != nil && wireReq.ExpiresAfter.Anchor == "" {
		exp := *wireReq.ExpiresAfter
		exp.Anchor = "created_at"
		wireReq.ExpiresAfter = &exp
	}
	out := &Upload{}
	if err := c.Impl.DoRequest(ctx, http.MethodPost, c.BaseURL+"/uploads", &wireReq, out); err != nil {
		return nil, err
	}
	return out, nil
}

// UploadPartAdd uploads a chunk of bytes to an active upload via POST /v1/uploads/{id}/parts.
func (c *Client) UploadPartAdd(ctx context.Context, uploadID string, data io.Reader) (*UploadPart, error) {
	// https://platform.openai.com/docs/api-reference/uploads/add-part
	if uploadID == "" {
		return nil, errors.New("upload ID is required")
	}
	if data == nil {
		return nil, errors.New("upload part data is required")
	}
	buf := bytes.Buffer{}
	w := multipart.NewWriter(&buf)
	part, err := w.CreateFormFile("data", "part")
	if err != nil {
		return nil, err
	}
	if _, err := io.Copy(part, data); err != nil {
		return nil, err
	}
	if err := w.Close(); err != nil {
		return nil, err
	}
	u := c.BaseURL + "/uploads/" + url.PathEscape(uploadID) + "/parts"
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, u, &buf)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", w.FormDataContentType())
	resp, err := c.Impl.Client.Do(req) //nolint:bodyclose // DecodeResponse closes the body.
	if err != nil {
		return nil, err
	}
	out := &UploadPart{}
	if err := c.Impl.DecodeResponse(resp, u, out); err != nil {
		return nil, err
	}
	return out, nil
}

// UploadComplete finalizes a chunked upload via POST /v1/uploads/{id}/complete.
func (c *Client) UploadComplete(ctx context.Context, uploadID string, req *UploadCompleteRequest) (*Upload, error) {
	// https://platform.openai.com/docs/api-reference/uploads/complete
	if uploadID == "" {
		return nil, errors.New("upload ID is required")
	}
	if req == nil {
		return nil, errors.New("upload complete request is required")
	}
	if err := req.Validate(); err != nil {
		return nil, err
	}
	out := &Upload{}
	u := c.BaseURL + "/uploads/" + url.PathEscape(uploadID) + "/complete"
	if err := c.Impl.DoRequest(ctx, http.MethodPost, u, req, out); err != nil {
		return nil, err
	}
	return out, nil
}

// UploadCancel cancels a pending chunked upload via POST /v1/uploads/{id}/cancel.
func (c *Client) UploadCancel(ctx context.Context, uploadID string) (*Upload, error) {
	// https://platform.openai.com/docs/api-reference/uploads/cancel
	if uploadID == "" {
		return nil, errors.New("upload ID is required")
	}
	out := &Upload{}
	u := c.BaseURL + "/uploads/" + url.PathEscape(uploadID) + "/cancel"
	if err := c.Impl.DoRequest(ctx, http.MethodPost, u, nil, out); err != nil {
		return nil, err
	}
	return out, nil
}

// BatchCreate creates and executes a batch from an uploaded file of requests.
func (c *Client) BatchCreate(ctx context.Context, req *BatchRequest) (Batch, error) {
	// https://platform.openai.com/docs/api-reference/batch/create
	var resp Batch
	err := c.Impl.DoRequest(ctx, http.MethodPost, c.BaseURL+"/batches", req, &resp)
	return resp, err
}

// BatchGet retrieves a batch by ID.
func (c *Client) BatchGet(ctx context.Context, id string) (Batch, error) {
	// https://platform.openai.com/docs/api-reference/batch/retrieve
	var out Batch
	u := c.BaseURL + "/batches/" + url.PathEscape(id)
	err := c.Impl.DoRequest(ctx, http.MethodGet, u, nil, &out)
	return out, err
}

// BatchCancel cancels an in-progress batch by ID.
func (c *Client) BatchCancel(ctx context.Context, id string) (Batch, error) {
	// https://platform.openai.com/docs/api-reference/batch/cancel
	var resp Batch
	u := c.BaseURL + "/batches/" + url.PathEscape(id) + "/cancel"
	err := c.Impl.DoRequest(ctx, http.MethodPost, u, nil, &resp)
	return resp, err
}

// BatchList lists organization batches with optional cursor pagination.
// Pass empty after and zero limit for the default first page.
func (c *Client) BatchList(ctx context.Context, after string, limit int64) (BatchListResponse, error) {
	// https://platform.openai.com/docs/api-reference/batch/list
	u := c.BaseURL + "/batches"
	q := url.Values{}
	if after != "" {
		q.Set("after", after)
	}
	if limit > 0 {
		q.Set("limit", strconv.FormatInt(limit, 10))
	}
	if len(q) != 0 {
		u += "?" + q.Encode()
	}
	var resp BatchListResponse
	err := c.Impl.DoRequest(ctx, http.MethodGet, u, nil, &resp)
	return resp, err
}

// RealtimeClientSecretCreate creates an ephemeral client secret for WebRTC or
// WebSocket Realtime sessions via POST /v1/realtime/client_secrets.
//
// https://developers.openai.com/api/reference/resources/realtime/subresources/client_secrets/methods/create
func (c *Client) RealtimeClientSecretCreate(ctx context.Context, req *RealtimeClientSecretRequest) (RealtimeClientSecretResponse, error) {
	var resp RealtimeClientSecretResponse
	if req != nil {
		if err := req.Validate(); err != nil {
			return resp, err
		}
	} else {
		req = &RealtimeClientSecretRequest{}
	}
	err := c.Impl.DoRequest(ctx, http.MethodPost, c.BaseURL+"/realtime/client_secrets", req, &resp)
	return resp, err
}

// DetectModelModalities tries its best to figure out the modality of a model.
//
// We may want to make this function overridable in the future by the client since this is going to break one
// day or another.
func (c *Client) DetectModelModalities(_ context.Context, model string) (genai.Modalities, error) {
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
	selectedMini := false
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
		// Keep Mini as the cheap choice when both image families are available.
		mini := strings.HasSuffix(m.ID, "-mini")
		if selectedModel == "" || mini && !selectedMini || mini == selectedMini && m.Created > created {
			created = m.Created
			selectedModel = m.ID
			selectedMini = mini
		}
	}
	if selectedModel == "" {
		return "", errors.New("failed to find a model automatically")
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

// PrepareRealtimePeer prepares a WebRTC peer for the client's gpt-realtime
// model. It accepts the options of [ConnectRealtimeSession] except PCM formats
// in [genai.RealtimeOptionAudio], which the SDP negotiates,
// [genai.RealtimeTurnManual], since a [genai.RealtimeSessionInfo.PeerMedia]
// session takes no [genai.RealtimeInputContent.Commit], and
// [genai.RealtimeOptionTranscription]. It validates them without a
// request.
//
// Other models return [base.ErrNotSupported].
func (c *Client) PrepareRealtimePeer(opts ...genai.RealtimeOption) (*RealtimePeer, error) {
	if m := c.Impl.Model; !strings.HasPrefix(m, "gpt-realtime") || strings.Contains(m, "translate") || strings.Contains(m, "whisper") {
		return nil, &base.ErrNotSupported{}
	}
	setup, err := newRealtimeSetup(c.Impl.Model, opts)
	if err != nil {
		return nil, err
	}
	var unsupported []string
	for _, opt := range opts {
		switch o := opt.(type) {
		case *genai.RealtimeOptionAudio:
			if o.InputFormat != (genai.AudioFormat{}) {
				unsupported = append(unsupported, "RealtimeOptionAudio.InputFormat")
			}
			if o.OutputFormat != (genai.AudioFormat{}) {
				unsupported = append(unsupported, "RealtimeOptionAudio.OutputFormat")
			}
		case genai.RealtimeTurnDetection:
			if o == genai.RealtimeTurnManual {
				unsupported = append(unsupported, internal.TypeName(o))
			}
		}
	}
	if len(unsupported) != 0 {
		return nil, fmt.Errorf("OpenAI Realtime over WebRTC: %w", &base.ErrNotSupported{Options: unsupported})
	}
	setup.session.Model = c.Impl.Model
	return &RealtimePeer{peer: realtime.NewPeer("OpenAI Realtime", &realtimeCalls{c: c, setup: setup}, false)}, nil
}

func (c *Client) doImageEditRequest(ctx context.Context, u string, req *ImageRequest, images []genai.Doc) (*http.Response, error) {
	buf := bytes.Buffer{}
	w := multipart.NewWriter(&buf)
	writeField := func(k, v string) error {
		if v == "" {
			return nil
		}
		return w.WriteField(k, v)
	}
	if err := w.WriteField("prompt", req.Prompt); err != nil {
		return nil, err
	}
	fields := [][2]string{
		{"model", req.Model},
		{"background", string(req.Background)},
		{"complexity", string(req.Complexity)},
		{"output_format", req.OutputFormat},
		{"quality", req.Quality},
		{"response_format", req.ResponseFormat},
		{"safety_identifier", req.SafetyIdentifier},
		{"size", req.Size},
		{"user", req.User},
	}
	for _, f := range fields {
		if err := writeField(f[0], f[1]); err != nil {
			return nil, err
		}
	}
	if req.FrameCount > 0 {
		if err := w.WriteField("frame_count", strconv.FormatInt(req.FrameCount, 10)); err != nil {
			return nil, err
		}
	}
	if req.FrameDurationMs > 0 {
		if err := w.WriteField("frame_duration_ms", strconv.FormatInt(req.FrameDurationMs, 10)); err != nil {
			return nil, err
		}
	}
	if req.N > 0 {
		if err := w.WriteField("n", strconv.FormatInt(req.N, 10)); err != nil {
			return nil, err
		}
	}
	if req.OutputCompression > 0 {
		if err := w.WriteField("output_compression", strconv.FormatInt(int64(req.OutputCompression), 10)); err != nil {
			return nil, err
		}
	}
	if req.PartialImages > 0 {
		if err := w.WriteField("partial_images", strconv.FormatInt(req.PartialImages, 10)); err != nil {
			return nil, err
		}
	}
	if req.Stream {
		if err := w.WriteField("stream", "true"); err != nil {
			return nil, err
		}
	}
	fieldName := "image"
	if len(images) > 1 {
		fieldName = "image[]"
	}
	for i := range images {
		h := make(textproto.MIMEHeader)
		h.Set("Content-Disposition", fmt.Sprintf("form-data; name=%q; filename=%q", fieldName, images[i].GetFilename()))
		h.Set("Content-Type", images[i].MIMEType())
		part, err := w.CreatePart(h)
		if err != nil {
			return nil, err
		}
		if _, err := io.Copy(part, images[i].Src); err != nil {
			return nil, err
		}
	}
	if err := w.Close(); err != nil {
		return nil, err
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, u, &buf)
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Content-Type", w.FormDataContentType())
	if req.Stream {
		httpReq.Header.Set("Accept", "text/event-stream")
	}
	return c.Impl.Client.Do(httpReq)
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

func imageFormatExt(format string) string {
	switch format {
	case "png", "webp", "gif", "svg":
		return format
	case "jpeg":
		return "jpg"
	default:
		return "jpg"
	}
}

func isImageModelMatch(id string, cheap bool) bool {
	if !strings.HasPrefix(id, "gpt-image") {
		return false
	}
	isMini := strings.HasSuffix(id, "-mini")
	if cheap {
		return isMini || strings.HasSuffix(id, "-flare")
	}
	return !isMini
}
