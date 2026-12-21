// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Wire types for Gemini Interactions speech, sourced from github.com/googleapis/go-genai
// tag v1.80.0, commit 27375d075c00f610108cf372a47ad59d26f155c5, interactions/models/interactions.
// This subset supports text/audio inputs, speech generation and transcription;
// agent, tool, image, video and conversation-message unions are not implemented.

package gemini

import (
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"io"
	"slices"

	"github.com/maruel/genai"
)

// InteractionRequest creates a model interaction with text/audio content blocks.
// Stream is controlled by the raw operation, which does not mutate the request.
// Store is a pointer because omitting it uses the server's default retention policy.
type InteractionRequest struct {
	Model                 string                       `json:"model"`
	Input                 []InteractionContent         `json:"input,omitzero"`
	ResponseFormat        *InteractionResponseFormat   `json:"response_format,omitzero"`
	GenerationConfig      *InteractionGenerationConfig `json:"generation_config,omitzero"`
	Store                 *bool                        `json:"store,omitzero"`
	Stream                bool                         `json:"stream,omitzero"`
	SystemInstruction     *string                      `json:"system_instruction,omitzero"`
	PreviousInteractionID string                       `json:"previous_interaction_id,omitzero"`
	Labels                map[string]string            `json:"labels,omitzero"`
	// ContinuationToken resumes decoding of an interaction whose status is
	// [InteractionRequiresContinuation]. Pass [InteractionResponse.ContinuationToken]
	// back unchanged. Per go-genai v1.80.0 interactions/continuation.go
	// hopRequest, a stored interaction (Store unset or true) resumes with
	// PreviousInteractionID set to [InteractionResponse.ID] and no Input, and
	// Store false resends the original Input; per its
	// incompleteContinuationWarning, each resume request re-bills the input
	// tokens.
	ContinuationToken string `json:"continuation_token,omitzero"`
	// MaxResponseBytes is a Go-only batch-response bound. Zero uses 1 MiB; raise
	// it explicitly for base64 batch audio. Streaming events remain limited to 1 MiB.
	MaxResponseBytes int64 `json:"-"`
}

// Validate checks the supported text/audio request shape. Input is required
// unless the request resumes with both PreviousInteractionID and
// ContinuationToken. Provider-specific model, voice,
// codec and transcription-mode constraints remain the server's authority.
func (r *InteractionRequest) Validate() error {
	if r.Model == "" {
		return errors.New("interaction model is required")
	}
	if len(r.Input) == 0 && (r.PreviousInteractionID == "" || r.ContinuationToken == "") {
		return errors.New("interaction input is required unless resuming with previous_interaction_id and continuation_token")
	}
	if r.MaxResponseBytes < 0 {
		return errors.New("interaction response limit must be positive")
	}
	for i := range r.Input {
		c := &r.Input[i]
		switch c.Type {
		case InteractionText:
			if c.Source != nil || c.Data != "" || c.URI != "" {
				return errors.New("text content cannot carry audio")
			}
		case InteractionAudio:
			n := 0
			if c.Source != nil {
				n++
			}
			if c.Data != "" {
				n++
			}
			if c.URI != "" {
				n++
			}
			if n != 1 || c.MIMEType == "" {
				return errors.New("audio requires MIME type and exactly one of Source, Data or URI")
			}
		default:
			return fmt.Errorf("unsupported interaction input type %q", c.Type)
		}
	}
	return nil
}

// stored reports whether the server stores the interaction, its default.
func (r *InteractionRequest) stored() bool {
	return r.Store == nil || *r.Store
}

// resume returns r continued from tok, mirroring go-genai v1.80.0
// interactions/continuation.go hopRequest: a stored interaction resumes from
// owner, the interaction that issued tok, without [InteractionRequest].Input;
// otherwise, or when owner is unknown, r is resent with tok.
func (r *InteractionRequest) resume(tok, owner string) *InteractionRequest {
	out := *r
	out.ContinuationToken = tok
	if owner != "" && r.stored() {
		out.PreviousInteractionID = owner
		out.Input = nil
	}
	return &out
}

// InteractionContentType identifies a supported content block or delta.
type InteractionContentType string

// Native wire values.
const (
	InteractionAudio               InteractionContentType = "audio"
	InteractionText                InteractionContentType = "text"
	InteractionTextAnnotationDelta InteractionContentType = "text_annotation_delta"
)

// InteractionContent is a text/audio content block or streamed content delta.
// [InteractionContent.Data] is base64-encoded audio. [InteractionContent.Source]
// is a Go-only alternative, mutually exclusive with [InteractionContent.Data]
// and [InteractionContent.URI]: an encoded audio file, rewound and consumed
// synchronously by each request. Its position changes; the caller retains
// ownership and must close it. HTTP retries use independent private spooled
// readers and never read it again, but [Client.Interaction] and
// [Client.InteractionStream] send continuation requests that read it again;
// with [Client.InteractionStream], it must stay valid until finish returns.
// Total encoded audio read from Sources is limited to 14 MB; JSON to 20 MB.
type InteractionContent struct {
	Type        InteractionContentType  `json:"type"`
	Text        string                  `json:"text,omitzero"`
	Data        string                  `json:"data,omitzero"`
	URI         string                  `json:"uri,omitzero"`
	MIMEType    string                  `json:"mime_type,omitzero"`
	SampleRate  int                     `json:"sample_rate,omitzero"`
	Channels    int                     `json:"channels,omitzero"`
	Annotations []InteractionAnnotation `json:"annotations,omitzero"`
	Source      io.ReadSeeker           `json:"-"`
}

// InteractionAnnotationType discriminates supported speech annotations.
type InteractionAnnotationType string

// Native wire values.
const (
	InteractionSpeechMetadata InteractionAnnotationType = "speech_metadata"
	InteractionWordInfo       InteractionAnnotationType = "word_info"
)

// InteractionAnnotation carries word timing/diarization or speech style metadata.
// Indexes count UTF-8 bytes; time offsets retain the provider's duration strings
// (for example "0.100s"). Pointer indexes preserve a present zero.
type InteractionAnnotation struct {
	Type        InteractionAnnotationType `json:"type"`
	Text        string                    `json:"text,omitzero"`
	Speaker     string                    `json:"speaker,omitzero"`
	StartIndex  *int                      `json:"start_index,omitzero"`
	EndIndex    *int                      `json:"end_index,omitzero"`
	StartOffset string                    `json:"start_offset,omitzero"`
	EndOffset   string                    `json:"end_offset,omitzero"`
	Style       string                    `json:"style,omitzero"`
}

// InteractionResponseFormat selects a single text or audio response format.
// Audio MIME type, sample rate, bit rate and delivery are provider/model dependent.
// Schema is a JSON Schema object used with text/application/json output.
// The provider's array-of-formats alternative is not implemented.
type InteractionResponseFormat struct {
	Type       InteractionContentType   `json:"type"`
	MIMEType   string                   `json:"mime_type,omitzero"`
	SampleRate int                      `json:"sample_rate,omitzero"`
	BitRate    int                      `json:"bit_rate,omitzero"`
	Delivery   InteractionAudioDelivery `json:"delivery,omitzero"`
	Schema     jsontext.Value           `json:"schema,omitzero"`
}

// InteractionAudioDelivery controls inline audio versus an output URI.
type InteractionAudioDelivery string

// Native wire values.
const (
	InteractionAudioInline InteractionAudioDelivery = "inline"
	InteractionAudioURI    InteractionAudioDelivery = "uri"
)

// InteractionGenerationConfig configures speech generation or transcription.
// [SpeechConfig] uses the native array form; the legacy speakers-object form is
// not implemented. Deprecated sampling settings and unrelated tools are omitted.
type InteractionGenerationConfig struct {
	SpeechConfig        []InteractionSpeechConfig       `json:"speech_config,omitzero"`
	TranscriptionConfig *InteractionTranscriptionConfig `json:"transcription_config,omitzero"`
	MaxOutputTokens     int                             `json:"max_output_tokens,omitzero"`
	Seed                *int                            `json:"seed,omitzero"`
	StopSequences       []string                        `json:"stop_sequences,omitzero"`
}

// InteractionSpeechConfig selects a voice and optional named speaker/language.
type InteractionSpeechConfig struct {
	Voice    string `json:"voice,omitzero"`
	Speaker  string `json:"speaker,omitzero"`
	Language string `json:"language,omitzero"`
}

// InteractionTranscriptionConfig sets language hints, vocabulary and recognition
// mode. CustomVocabulary cannot be combined with diarization or word timestamps.
type InteractionTranscriptionConfig struct {
	LanguageCodes    []string                      `json:"language_codes,omitzero"`
	CustomVocabulary []string                      `json:"custom_vocabulary,omitzero"`
	Mode             *InteractionTranscriptionMode `json:"mode,omitzero"`
}

// InteractionTranscriptionModeType identifies the native recognition mode.
type InteractionTranscriptionModeType string

// Native wire values.
const (
	InteractionTranscriptionSmart    InteractionTranscriptionModeType = "smart"
	InteractionTranscriptionVerbatim InteractionTranscriptionModeType = "verbatim"
)

// InteractionTranscriptionMode uses the native object form of mode. Verbatim
// supports "speaker" diarization and "word" timestamp granularities; smart can
// supply SourceText for voice-driven editing. Legacy string modes are omitted.
type InteractionTranscriptionMode struct {
	Type                   InteractionTranscriptionModeType `json:"type"`
	DiarizationMode        string                           `json:"diarization_mode,omitzero"`
	TimestampGranularities []string                         `json:"timestamp_granularities,omitzero"`
	SourceText             *string                          `json:"source_text,omitzero"`
}

// InteractionState is the provider's interaction state.
type InteractionState string

// Native wire values.
const (
	InteractionBudgetExceeded       InteractionState = "budget_exceeded"
	InteractionCancelled            InteractionState = "cancelled"
	InteractionCompleted            InteractionState = "completed"
	InteractionFailed               InteractionState = "failed"
	InteractionIdle                 InteractionState = "idle"
	InteractionInProgress           InteractionState = "in_progress"
	InteractionIncomplete           InteractionState = "incomplete"
	InteractionQueued               InteractionState = "queued"
	InteractionRequiresAction       InteractionState = "requires_action"
	InteractionRequiresContinuation InteractionState = "requires_continuation"
)

// resumable reports whether a stream that ended in state s can resume from a
// token; empty is a stream that ended before any state, as in go-genai v1.80.0
// interactions/continuation.go isResumableStreamHopStatus.
func (s InteractionState) resumable() bool {
	return s == "" || s == InteractionInProgress || s == InteractionRequiresContinuation
}

// InteractionResponse is a speech-scoped interaction resource. Lifecycle events
// contain partial resources and may omit fields present in batch responses.
// Text is in Steps, not the official SDK's derived output_text convenience field.
// [InteractionResponse.ContinuationToken] is set when [InteractionResponse.Status]
// is [InteractionRequiresContinuation].
type InteractionResponse struct {
	ID                    string                       `json:"id,omitzero"`
	Model                 string                       `json:"model,omitzero"`
	Status                InteractionState             `json:"status,omitzero"`
	Created               string                       `json:"created,omitzero"`
	Updated               string                       `json:"updated,omitzero"`
	Errors                []InteractionError           `json:"errors,omitzero"`
	Steps                 []InteractionStep            `json:"steps,omitzero"`
	Usage                 *InteractionUsage            `json:"usage,omitzero"`
	ContinuationToken     string                       `json:"continuation_token,omitzero"`
	PreviousInteractionID string                       `json:"previous_interaction_id,omitzero"`
	GenerationConfig      *InteractionGenerationConfig `json:"generation_config,omitzero"`
	ResponseFormat        *InteractionResponseFormat   `json:"response_format,omitzero"`
	Labels                map[string]string            `json:"labels,omitzero"`
	// ContinuationIDs lists, in order, the IDs of the interactions that
	// [Client.Interaction] merged into this response; the last one is
	// [InteractionResponse.ID].
	ContinuationIDs []string `json:"continuation_ids,omitzero"`
}

// checkEnded reports the errors of a final interaction, or a status other than
// [InteractionCompleted] or [InteractionRequiresContinuation].
func (s *InteractionResponse) checkEnded() error {
	if len(s.Errors) != 0 {
		errs := make([]error, 0, len(s.Errors))
		for i := range s.Errors {
			errs = append(errs, &s.Errors[i])
		}
		return errors.Join(errs...)
	}
	if s.Status != InteractionCompleted && s.Status != InteractionRequiresContinuation {
		return fmt.Errorf("speech interaction ended with status %q", s.Status)
	}
	return nil
}

// nextContinuationToken returns the token to continue s from, or "" to stop:
// s must require continuation with a token other than sent, the token it was
// requested with, as in go-genai v1.80.0 interactions/continuation.go
// nextUnaryHopToken.
func (s *InteractionResponse) nextContinuationToken(sent string) string {
	if s.Status != InteractionRequiresContinuation || s.ContinuationToken == sent {
		return ""
	}
	return s.ContinuationToken
}

// InteractionStepType identifies supported speech step payloads.
type InteractionStepType string

// Native wire values.
const (
	InteractionModelOutput InteractionStepType = "model_output"
	InteractionUserInput   InteractionStepType = "user_input"
)

// InteractionStep carries content from a model output or user input step.
// Error preserves the native google.rpc.Status error reported on model output.
type InteractionStep struct {
	ID      string                `json:"id,omitzero"`
	Type    InteractionStepType   `json:"type"`
	Content []InteractionContent  `json:"content,omitzero"`
	Error   *InteractionStepError `json:"error,omitzero"`
}

// InteractionStepError is a native google.rpc.Status on a model-output step.
type InteractionStepError struct {
	Code    int              `json:"code,omitzero"`
	Message string           `json:"message,omitzero"`
	Details []jsontext.Value `json:"details,omitzero"`
}

// InteractionUsage contains native token accounting for speech interactions.
type InteractionUsage struct {
	TotalTokens             int                         `json:"total_tokens,omitzero"`
	TotalInputTokens        int                         `json:"total_input_tokens,omitzero"`
	TotalOutputTokens       int                         `json:"total_output_tokens,omitzero"`
	TotalCachedTokens       int                         `json:"total_cached_tokens,omitzero"`
	TotalThoughtTokens      int                         `json:"total_thought_tokens,omitzero"`
	TotalToolUseTokens      int                         `json:"total_tool_use_tokens,omitzero"`
	InitialInputTokens      int                         `json:"initial_input_tokens,omitzero"`
	InputTokensByModality   []InteractionModalityTokens `json:"input_tokens_by_modality,omitzero"`
	OutputTokensByModality  []InteractionModalityTokens `json:"output_tokens_by_modality,omitzero"`
	CachedTokensByModality  []InteractionModalityTokens `json:"cached_tokens_by_modality,omitzero"`
	ToolUseTokensByModality []InteractionModalityTokens `json:"tool_use_tokens_by_modality,omitzero"`
	// TotalAudioSeconds, TotalAudioVideoSeconds and TotalStandbySeconds are the
	// disjoint billed durations of a live interaction, each at its own rate.
	TotalAudioSeconds      float64 `json:"total_audio_seconds,omitzero"`
	TotalAudioVideoSeconds float64 `json:"total_audio_video_seconds,omitzero"`
	TotalStandbySeconds    float64 `json:"total_standby_seconds,omitzero"`
}

// To copies the token counts into out, leaving the other fields intact.
// Thought tokens are counted in OutputTokens and reported as ReasoningTokens.
// The billed durations of a live interaction add up to SessionSeconds.
func (u *InteractionUsage) To(out *genai.Usage) {
	out.InputTokens = int64(u.TotalInputTokens)
	out.InputCachedTokens = int64(u.TotalCachedTokens)
	out.ReasoningTokens = int64(u.TotalThoughtTokens)
	out.OutputTokens = int64(u.TotalOutputTokens + u.TotalToolUseTokens + u.TotalThoughtTokens)
	out.TotalTokens = int64(u.TotalTokens)
	out.SessionSeconds = u.TotalAudioSeconds + u.TotalAudioVideoSeconds + u.TotalStandbySeconds
}

// add sums every count of o into u except
// [InteractionUsage].InitialInputTokens, mirroring
// go-genai v1.80.0 interactions/continuation.go mergeUsagesWithFirst.
func (u *InteractionUsage) add(o *InteractionUsage) {
	u.TotalTokens += o.TotalTokens
	u.TotalInputTokens += o.TotalInputTokens
	u.TotalOutputTokens += o.TotalOutputTokens
	u.TotalCachedTokens += o.TotalCachedTokens
	u.TotalThoughtTokens += o.TotalThoughtTokens
	u.TotalToolUseTokens += o.TotalToolUseTokens
	u.TotalAudioSeconds += o.TotalAudioSeconds
	u.TotalAudioVideoSeconds += o.TotalAudioVideoSeconds
	u.TotalStandbySeconds += o.TotalStandbySeconds
	u.InputTokensByModality = addModalityTokens(u.InputTokensByModality, o.InputTokensByModality)
	u.OutputTokensByModality = addModalityTokens(u.OutputTokensByModality, o.OutputTokensByModality)
	u.CachedTokensByModality = addModalityTokens(u.CachedTokensByModality, o.CachedTokensByModality)
	u.ToolUseTokensByModality = addModalityTokens(u.ToolUseTokensByModality, o.ToolUseTokensByModality)
}

// InteractionModality is the Interactions API's lowercase modality vocabulary,
// distinct from generateContent's uppercase Modality values.
type InteractionModality string

// Speech modality wire values.
const (
	InteractionModalityAudio InteractionModality = "audio"
	InteractionModalityText  InteractionModality = "text"
)

// InteractionModalityTokens is a native modality/token-count pair.
type InteractionModalityTokens struct {
	Modality InteractionModality `json:"modality"`
	Tokens   int                 `json:"tokens"`
}

// addModalityTokens sums src into dst per modality, keeping the first
// occurrence order, as in go-genai v1.80.0 interactions/continuation.go
// mergeModalityTokens.
func addModalityTokens(dst, src []InteractionModalityTokens) []InteractionModalityTokens {
	for _, m := range src {
		if i := slices.IndexFunc(dst, func(d InteractionModalityTokens) bool { return d.Modality == m.Modality }); i >= 0 {
			dst[i].Tokens += m.Tokens
		} else {
			dst = append(dst, m)
		}
	}
	return dst
}

// InteractionEventType discriminates a native Interactions SSE event.
type InteractionEventType string

// Native wire values.
const (
	InteractionEventCompleted InteractionEventType = "interaction.completed"
	InteractionEventCreated   InteractionEventType = "interaction.created"
	InteractionEventDelta     InteractionEventType = "step.delta"
	InteractionEventError     InteractionEventType = "error"
	InteractionEventStart     InteractionEventType = "step.start"
	InteractionEventStatus    InteractionEventType = "interaction.status_update"
	InteractionEventStop      InteractionEventType = "step.stop"
)

// InteractionEvent is a speech-scoped SSE event. Fields are selected by
// [InteractionEvent.EventType]: lifecycle uses [InteractionEvent.Interaction];
// step.start uses [InteractionEvent.Step]; step.delta uses
// [InteractionEvent.Delta]; step.stop uses [InteractionEvent.StepUsage]; status
// updates use [InteractionEvent.Status], [InteractionEvent.InteractionID],
// [InteractionEvent.Usage] and [InteractionEvent.ContinuationToken]; errors use
// [InteractionEvent.Error]. [InteractionEvent.Index] preserves the step index and
// [InteractionEvent.EventID] the provider's stream resume token. A status
// update's continuation token resumes decoding from the latest checkpoint after
// a disconnected stream.
type InteractionEvent struct {
	EventType         InteractionEventType      `json:"event_type"`
	EventID           string                    `json:"event_id,omitzero"`
	InteractionID     string                    `json:"interaction_id,omitzero"`
	Index             *int                      `json:"index,omitzero"`
	Delta             InteractionContent        `json:"delta,omitzero"`
	Step              InteractionStep           `json:"step,omitzero"`
	Interaction       InteractionResponse       `json:"interaction,omitzero"`
	Error             *InteractionError         `json:"error,omitzero"`
	Status            InteractionState          `json:"status,omitzero"`
	Usage             *InteractionUsage         `json:"usage,omitzero"`
	StepUsage         *InteractionUsage         `json:"step_usage,omitzero"`
	Metadata          *InteractionEventMetadata `json:"metadata,omitzero"`
	ContinuationToken string                    `json:"continuation_token,omitzero"`
}

// hopID returns the ID of the interaction e belongs to, if it carries one, as
// in go-genai v1.80.0 interactions/continuation.go eventInteractionID.
func (e *InteractionEvent) hopID() string {
	if e.EventType == InteractionEventStatus {
		return e.InteractionID
	}
	return e.Interaction.ID
}

// continuationState returns the state and resume token after e, given those
// before it, as in go-genai v1.80.0 interactions/continuation.go
// hopContinuationState. The interaction.completed snapshot is authoritative: a
// missing token clears an earlier one.
func (e *InteractionEvent) continuationState(state InteractionState, tok string) (next InteractionState, nextTok string) {
	switch e.EventType {
	case InteractionEventError:
		// The stream failed; it cannot resume.
		return InteractionFailed, ""
	case InteractionEventCreated, InteractionEventCompleted:
		if e.Interaction.Status != "" {
			state = e.Interaction.Status
		}
		if e.Interaction.ContinuationToken != "" || e.EventType == InteractionEventCompleted {
			tok = e.Interaction.ContinuationToken
		}
	case InteractionEventStatus:
		if e.Status != "" {
			state = e.Status
		}
		if e.ContinuationToken != "" {
			tok = e.ContinuationToken
		}
	default:
	}
	return state, tok
}

// outputSinceCheckpoint reports whether output was yielded since the latest
// resume token once e is, given the value before it, as in go-genai v1.80.0
// interactions/continuation.go hasContentSinceCheckpoint. Lifecycle events
// carry no output; a checkpoint token or the final snapshot resets it.
func (e *InteractionEvent) outputSinceCheckpoint(before bool) bool {
	switch e.EventType {
	case InteractionEventStatus:
		return before && e.ContinuationToken == ""
	case InteractionEventCompleted:
		return false
	case InteractionEventCreated:
		return before
	default:
		return true
	}
}

// InteractionEventMetadata accompanies deltas with cumulative token accounting.
type InteractionEventMetadata struct {
	TotalUsage *InteractionUsage `json:"total_usage,omitzero"`
}

// InteractionError is an error reported within an Interactions speech response.
// HTTP failures retain the provider's [ErrorResponse] type.
type InteractionError struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

// Error implements error.
func (e *InteractionError) Error() string { return "gemini interaction " + e.Code + ": " + e.Message }
