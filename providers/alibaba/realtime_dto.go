// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Wire types for Qwen-Audio-Realtime setup and conversation events.
//
// Source: https://github.com/dashscope/dashscope-sdk-python/blob/c39ed04fead0665460d1ef619989aa2adacf708e/dashscope/resources/audio/realtime.py
// Event payloads: https://docs.qwencloud.com/api-reference/qwen-audio-realtime/client-events
// and https://docs.qwencloud.com/api-reference/qwen-audio-realtime/server-events.

package alibaba

import (
	"cmp"
	"fmt"

	"github.com/maruel/genai"
)

// RealtimeClientEvent is the type of a client event.
type RealtimeClientEvent string

// Client event types.
const (
	RealtimeClientConversationItemCreate   RealtimeClientEvent = "conversation.item.create"
	RealtimeClientConversationItemDelete   RealtimeClientEvent = "conversation.item.delete"
	RealtimeClientConversationItemRetrieve RealtimeClientEvent = "conversation.item.retrieve"
	RealtimeClientInputAudioBufferAppend   RealtimeClientEvent = "input_audio_buffer.append"
	RealtimeClientInputAudioBufferClear    RealtimeClientEvent = "input_audio_buffer.clear"
	RealtimeClientInputAudioBufferCommit   RealtimeClientEvent = "input_audio_buffer.commit"
	RealtimeClientResponseCancel           RealtimeClientEvent = "response.cancel"
	RealtimeClientResponseCreate           RealtimeClientEvent = "response.create"
	RealtimeClientSessionUpdate            RealtimeClientEvent = "session.update"
)

// RealtimeServerEvent is the type of a server event.
type RealtimeServerEvent string

// Server event types.
const (
	RealtimeServerConversationItemAmbientAudioTranscriptionCompleted RealtimeServerEvent = "conversation.item.ambient_audio_transcription.completed"
	RealtimeServerConversationItemAmbientAudioTranscriptionDelta     RealtimeServerEvent = "conversation.item.ambient_audio_transcription.delta"
	RealtimeServerConversationItemCreated                            RealtimeServerEvent = "conversation.item.created"
	RealtimeServerConversationItemDeleted                            RealtimeServerEvent = "conversation.item.deleted"
	RealtimeServerConversationItemInputAudioTranscriptionCompleted   RealtimeServerEvent = "conversation.item.input_audio_transcription.completed"
	RealtimeServerConversationItemInputAudioTranscriptionDelta       RealtimeServerEvent = "conversation.item.input_audio_transcription.delta"
	RealtimeServerConversationItemInputAudioTranscriptionFailed      RealtimeServerEvent = "conversation.item.input_audio_transcription.failed"
	RealtimeServerConversationItemRetrieved                          RealtimeServerEvent = "conversation.item.retrieved"
	RealtimeServerError                                              RealtimeServerEvent = "error"
	RealtimeServerInputAudioBufferCleared                            RealtimeServerEvent = "input_audio_buffer.cleared"
	RealtimeServerInputAudioBufferCommitted                          RealtimeServerEvent = "input_audio_buffer.committed"
	RealtimeServerInputAudioBufferSpeechStarted                      RealtimeServerEvent = "input_audio_buffer.speech_started"
	RealtimeServerInputAudioBufferSpeechStopped                      RealtimeServerEvent = "input_audio_buffer.speech_stopped"
	RealtimeServerResponseAudioDelta                                 RealtimeServerEvent = "response.audio.delta"
	RealtimeServerResponseAudioDone                                  RealtimeServerEvent = "response.audio.done"
	RealtimeServerResponseAudioTranscriptDelta                       RealtimeServerEvent = "response.audio_transcript.delta"
	RealtimeServerResponseAudioTranscriptDone                        RealtimeServerEvent = "response.audio_transcript.done"
	RealtimeServerResponseContentPartAdded                           RealtimeServerEvent = "response.content_part.added"
	RealtimeServerResponseContentPartDone                            RealtimeServerEvent = "response.content_part.done"
	RealtimeServerResponseCreated                                    RealtimeServerEvent = "response.created"
	RealtimeServerResponseDone                                       RealtimeServerEvent = "response.done"
	RealtimeServerResponseFunctionCallArgumentsDelta                 RealtimeServerEvent = "response.function_call_arguments.delta"
	RealtimeServerResponseFunctionCallArgumentsDone                  RealtimeServerEvent = "response.function_call_arguments.done"
	RealtimeServerResponseOutputItemAdded                            RealtimeServerEvent = "response.output_item.added"
	RealtimeServerResponseOutputItemDone                             RealtimeServerEvent = "response.output_item.done"
	RealtimeServerResponseTextDelta                                  RealtimeServerEvent = "response.text.delta"
	RealtimeServerResponseTextDone                                   RealtimeServerEvent = "response.text.done"
	RealtimeServerSessionCreated                                     RealtimeServerEvent = "session.created"
	RealtimeServerSessionUpdated                                     RealtimeServerEvent = "session.updated"
	RealtimeServerVoiceprintAudioListCompleted                       RealtimeServerEvent = "voiceprint_audio_list.completed"
	RealtimeServerVoiceprintAudioListFailed                          RealtimeServerEvent = "voiceprint_audio_list.failed"
	RealtimeServerVoiceprintAudioListInProgress                      RealtimeServerEvent = "voiceprint_audio_list.in_progress"
)

// RealtimeItemType is the type of a conversation item.
type RealtimeItemType string

// Conversation item types.
const (
	RealtimeItemFunctionCall       RealtimeItemType = "function_call"
	RealtimeItemFunctionCallOutput RealtimeItemType = "function_call_output"
	RealtimeItemMessage            RealtimeItemType = "message"
)

// RealtimeRole is the author of a message item.
type RealtimeRole string

// Message roles.
const (
	RealtimeRoleAssistant RealtimeRole = "assistant"
	RealtimeRoleSystem    RealtimeRole = "system"
	RealtimeRoleUser      RealtimeRole = "user"
)

// RealtimePartType is the type of a message content part.
type RealtimePartType string

// Content part types.
const (
	RealtimePartAudio      RealtimePartType = "audio"
	RealtimePartInputAudio RealtimePartType = "input_audio"
	RealtimePartInputText  RealtimePartType = "input_text"
	RealtimePartOutputText RealtimePartType = "output_text"
	RealtimePartText       RealtimePartType = "text"
)

// RealtimeTurnDetectionType is the server voice activity detection mode.
type RealtimeTurnDetectionType string

// Turn detection modes.
const (
	// RealtimeTurnServerVAD detects turns from acoustic features. It is the
	// default.
	RealtimeTurnServerVAD RealtimeTurnDetectionType = "server_vad"
	// RealtimeTurnSmartTurn also uses semantics, so filler sounds neither
	// start a turn nor interrupt playback.
	RealtimeTurnSmartTurn RealtimeTurnDetectionType = "smart_turn"
	// RealtimeTurnSmartTurnV2 also ignores bystanders and unrelated
	// interjections.
	RealtimeTurnSmartTurnV2 RealtimeTurnDetectionType = "smart_turn_v2"
)

// RealtimeResponseStatus is the outcome of response.done.
type RealtimeResponseStatus string

// Response statuses.
const (
	// RealtimeStatusCancelled reports a response interrupted by speech or by
	// response.cancel.
	RealtimeStatusCancelled RealtimeResponseStatus = "cancelled"
	RealtimeStatusCompleted RealtimeResponseStatus = "completed"
	// RealtimeStatusFailed reports an LLM or TTS error.
	RealtimeStatusFailed RealtimeResponseStatus = "failed"
)

// RealtimeCancelReason explains a cancelled response.
type RealtimeCancelReason string

// Cancellation reasons.
const (
	// RealtimeCancelClientCancelled reports a response.cancel.
	RealtimeCancelClientCancelled RealtimeCancelReason = "client_cancelled"
	// RealtimeCancelTurnDetected reports an interruption by voice activity.
	RealtimeCancelTurnDetected RealtimeCancelReason = "turn_detected"
)

// RealtimeAudioFormat is an audio stream format.
type RealtimeAudioFormat string

// Audio formats.
const (
	// RealtimeAudioPCM is mono PCM16: 16 kHz input and 24 kHz output. It is the
	// only format and the default.
	RealtimeAudioPCM RealtimeAudioFormat = "pcm"
)

// RealtimeLanguage is the language of input transcription or speech output.
type RealtimeLanguage string

// Validate rejects a language the server does not list.
func (l RealtimeLanguage) Validate() error {
	switch l {
	case RealtimeLanguageArabic, RealtimeLanguageChinese, RealtimeLanguageEnglish, RealtimeLanguageFrench, RealtimeLanguageGerman,
		RealtimeLanguageIndonesian, RealtimeLanguageItalian, RealtimeLanguageJapanese, RealtimeLanguageKorean,
		RealtimeLanguagePortuguese, RealtimeLanguageRussian, RealtimeLanguageSpanish, RealtimeLanguageThai, RealtimeLanguageVietnamese:
		return nil
	default:
		return fmt.Errorf("alibaba realtime language %q is not supported", string(l))
	}
}

// Languages.
const (
	RealtimeLanguageArabic     RealtimeLanguage = "ar"
	RealtimeLanguageChinese    RealtimeLanguage = "zh"
	RealtimeLanguageEnglish    RealtimeLanguage = "en"
	RealtimeLanguageFrench     RealtimeLanguage = "fr"
	RealtimeLanguageGerman     RealtimeLanguage = "de"
	RealtimeLanguageIndonesian RealtimeLanguage = "id"
	RealtimeLanguageItalian    RealtimeLanguage = "it"
	RealtimeLanguageJapanese   RealtimeLanguage = "ja"
	RealtimeLanguageKorean     RealtimeLanguage = "ko"
	RealtimeLanguagePortuguese RealtimeLanguage = "pt"
	RealtimeLanguageRussian    RealtimeLanguage = "ru"
	RealtimeLanguageSpanish    RealtimeLanguage = "es"
	RealtimeLanguageThai       RealtimeLanguage = "th"
	RealtimeLanguageVietnamese RealtimeLanguage = "vi"
)

// RealtimeObject identifies a wire object.
type RealtimeObject string

// Wire objects.
const (
	RealtimeObjectItem     RealtimeObject = "realtime.item"
	RealtimeObjectResponse RealtimeObject = "realtime.response"
	RealtimeObjectSession  RealtimeObject = "realtime.session"
)

// RealtimeClientMessage is one client event. Type selects the fields that apply.
type RealtimeClientMessage struct {
	Type    RealtimeClientEvent `json:"type"`
	Session *RealtimeConfig     `json:"session,omitzero"`
	// PreviousItemID places a created item after this one instead of last.
	PreviousItemID string        `json:"previous_item_id,omitzero"`
	Item           *RealtimeItem `json:"item,omitzero"`
	// ItemID names the item to retrieve or delete.
	ItemID   string                   `json:"item_id,omitzero"`
	Audio    []byte                   `json:"audio,omitzero"`
	Response *RealtimeResponseRequest `json:"response,omitzero"`
}

// RealtimeResponseRequest overrides the session settings for one
// response.create.
type RealtimeResponseRequest struct {
	Modalities genai.Modalities `json:"modalities,omitzero"`
	Voice      string           `json:"voice,omitzero"`
}

// RealtimeConfig is the session.update session payload.
type RealtimeConfig struct {
	Modalities         genai.Modalities            `json:"modalities,omitzero"`
	Instructions       string                      `json:"instructions,omitzero"`
	Voice              string                      `json:"voice,omitzero"`
	TurnDetection      *RealtimeTurnDetection      `json:"turn_detection"` // Null selects push-to-talk.
	InputTranscription *RealtimeInputTranscription `json:"input_audio_transcription,omitzero"`
	Tools              []Tool                      `json:"tools,omitzero"`
	// SpeechRate is 0.5 to 2.0; the server default is 1.0.
	SpeechRate float64 `json:"speech_rate,omitzero"`
	// EnableSpeechEmotion defaults to true on the server.
	EnableSpeechEmotion *bool                `json:"enable_speech_emotion,omitzero"`
	InputAudioFormat    RealtimeAudioFormat  `json:"input_audio_format,omitzero"`
	OutputAudioFormat   RealtimeAudioFormat  `json:"output_audio_format,omitzero"`
	OutputAudio         *RealtimeOutputAudio `json:"output_audio,omitzero"`
	// MaxHistoryTurns is 1 to 50; the server default is 20.
	MaxHistoryTurns int                    `json:"max_history_turns,omitzero"`
	EnableSearch    bool                   `json:"enable_search,omitzero"`
	SearchOptions   *RealtimeSearchOptions `json:"search_options,omitzero"`
}

// RealtimeTurnDetection selects server voice activity detection.
type RealtimeTurnDetection struct {
	Type RealtimeTurnDetectionType `json:"type,omitzero"`
	// Threshold is the VAD sensitivity; lower values detect fainter sounds.
	Threshold         float64 `json:"threshold,omitzero"`
	SilenceDurationMS int     `json:"silence_duration_ms,omitzero"`
	// VoiceprintAudioURLs registers the speakers whose voice counts as input.
	VoiceprintAudioURLs []string `json:"voiceprint_audio_urls,omitzero"`
}

// RealtimeInputTranscription configures input audio transcription.
type RealtimeInputTranscription struct {
	// Model is the transcription model the server reports, such as fun-asr.
	Model    string           `json:"model,omitzero"`
	Language RealtimeLanguage `json:"language,omitzero"`
	Corpus   *RealtimeCorpus  `json:"corpus,omitzero"`
}

// RealtimeCorpus holds instant transcription hotwords.
type RealtimeCorpus struct {
	// Vocabulary maps each hotword to its weight: 1 to 5, or 50 for a super
	// hotword. An empty non-nil map clears the hotwords.
	Vocabulary map[string]int `json:"vocabulary,omitzero"`
}

// RealtimeOutputAudio configures speech synthesis.
type RealtimeOutputAudio struct {
	// Language is the target speech language.
	Language RealtimeLanguage `json:"language,omitzero"`
}

// RealtimeSearchOptions configures web search.
type RealtimeSearchOptions struct {
	EnableSource bool `json:"enable_source,omitzero"`
}

// RealtimeServerMessage is one server event. Type selects the fields that apply.
type RealtimeServerMessage struct {
	Type           RealtimeServerEvent    `json:"type"`
	EventID        string                 `json:"event_id"`
	Session        *RealtimeSessionConfig `json:"session"`
	ResponseID     string                 `json:"response_id"`
	PreviousItemID string                 `json:"previous_item_id"`
	ItemID         string                 `json:"item_id"`
	OutputIndex    int                    `json:"output_index"`
	ContentIndex   int                    `json:"content_index"`
	AudioStartMS   int64                  `json:"audio_start_ms"`
	AudioEndMS     int64                  `json:"audio_end_ms"`
	// Reason is turn_invalid on a speech_stopped without semantic content, in
	// the smart_turn modes, and the failure on voiceprint_audio_list.failed.
	Reason     string            `json:"reason"`
	Item       *RealtimeItem     `json:"item"`
	Part       *RealtimePart     `json:"part"`
	CallID     string            `json:"call_id"`
	Name       string            `json:"name"`
	Arguments  string            `json:"arguments"`
	Delta      *string           `json:"delta"`
	Text       *string           `json:"text"`
	Stash      *string           `json:"stash"`
	Transcript *string           `json:"transcript"`
	Response   *RealtimeResponse `json:"response"`
	Error      *RealtimeError    `json:"error"`
}

// RealtimeSessionConfig is the session of session.created and session.updated.
type RealtimeSessionConfig struct {
	ID                 string                      `json:"id"`
	Object             RealtimeObject              `json:"object"`
	Model              string                      `json:"model"`
	Modalities         genai.Modalities            `json:"modalities"`
	Voice              string                      `json:"voice"`
	InputTranscription *RealtimeInputTranscription `json:"input_audio_transcription"`
	TurnDetection      *RealtimeTurnDetection      `json:"turn_detection"`
}

// RealtimeItem is a conversation item: a message, a function call or a
// function call output.
type RealtimeItem struct {
	ID     string           `json:"id,omitzero"`
	Object RealtimeObject   `json:"object,omitzero"`
	Type   RealtimeItemType `json:"type"`
	// Status is the item state, such as in_progress or completed.
	Status    string         `json:"status,omitzero"`
	Role      RealtimeRole   `json:"role,omitzero"`
	CallID    string         `json:"call_id,omitzero"`
	Name      string         `json:"name,omitzero"`
	Arguments string         `json:"arguments,omitzero"`
	Output    string         `json:"output,omitzero"`
	Content   []RealtimePart `json:"content,omitzero"`
}

// RealtimePart is one content part of a message item.
type RealtimePart struct {
	Type RealtimePartType `json:"type"`
	Text string           `json:"text,omitzero"`
	// Audio is input_audio's PCM, base64 encoded on the wire.
	Audio []byte `json:"audio,omitzero"`
	// Transcript is the text of an audio part.
	Transcript string `json:"transcript,omitzero"`
}

// RealtimeResponse is the response of response.done.
type RealtimeResponse struct {
	ID            string                 `json:"id"`
	Object        RealtimeObject         `json:"object"`
	Status        RealtimeResponseStatus `json:"status"`
	StatusDetails *RealtimeStatusDetails `json:"status_details"`
	Modalities    genai.Modalities       `json:"modalities"`
	Voice         string                 `json:"voice"`
	Output        []RealtimeItem         `json:"output"`
	// Usage is absent from the server events page but sent on response.done.
	Usage *RealtimeUsage `json:"usage"`
}

// RealtimeStatusDetails explains a cancelled or failed response.
type RealtimeStatusDetails struct {
	Type string `json:"type"`
	// Reason is set on a cancelled response.
	Reason RealtimeCancelReason `json:"reason"`
}

// RealtimeUsage is the token usage of a response.
type RealtimeUsage struct {
	Input  int64 `json:"input_tokens"`
	Output int64 `json:"output_tokens"`
	Total  int64 `json:"total_tokens"`
}

// RealtimeError is the error of an error or a failed input transcription event.
type RealtimeError struct {
	// Type is the error type, such as invalid_request_error (the connection
	// stays open), server_error or transcription_error.
	Type    string `json:"type"`
	Code    string `json:"code"`
	EventID string `json:"event_id"`
	Message string `json:"message"`
	Param   string `json:"param"`
}

func (e *RealtimeError) portable() *genai.RealtimeError {
	return &genai.RealtimeError{Code: e.Code, EventID: e.EventID, Message: cmp.Or(e.Message, "Alibaba realtime rejected an operation")}
}
