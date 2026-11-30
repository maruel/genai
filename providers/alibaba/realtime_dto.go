// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Wire types for Qwen-Audio-Realtime setup and conversation events.
//
// Source: https://github.com/dashscope/dashscope-sdk-python/blob/c39ed04fead0665460d1ef619989aa2adacf708e/dashscope/resources/audio/realtime.py
// Event payloads: https://docs.qwencloud.com/api-reference/qwen-audio-realtime/client-events
// and https://docs.qwencloud.com/api-reference/qwen-audio-realtime/server-events.

package alibaba

import "github.com/maruel/genai"

type realtimeClientMessage struct {
	Type    string          `json:"type"`
	Session *realtimeConfig `json:"session,omitzero"`
	Item    *realtimeItem   `json:"item,omitzero"`
	Audio   []byte          `json:"audio,omitzero"`
}

type realtimeConfig struct {
	Modalities         genai.Modalities            `json:"modalities"`
	Instructions       string                      `json:"instructions,omitzero"`
	Voice              string                      `json:"voice,omitzero"`
	TurnDetection      *realtimeTurnDetection      `json:"turn_detection"` // Null selects push-to-talk.
	InputTranscription *realtimeInputTranscription `json:"input_audio_transcription,omitzero"`
	Tools              []Tool                      `json:"tools,omitzero"`
}

type realtimeTurnDetection struct {
	Type string `json:"type"`
}

type realtimeInputTranscription struct {
	Language string `json:"language,omitzero"`
}

type realtimeServerMessage struct {
	Type         string                 `json:"type"`
	Session      *realtimeSessionConfig `json:"session"`
	ResponseID   string                 `json:"response_id"`
	ItemID       string                 `json:"item_id"`
	ContentIndex int                    `json:"content_index"`
	Delta        *string                `json:"delta"`
	Text         *string                `json:"text"`
	Stash        *string                `json:"stash"`
	Transcript   *string                `json:"transcript"`
	Response     *realtimeResponse      `json:"response"`
	Error        *realtimeError         `json:"error"`
}

type realtimeSessionConfig struct {
	ID            string                 `json:"id"`
	Model         string                 `json:"model"`
	Modalities    genai.Modalities       `json:"modalities"`
	Voice         string                 `json:"voice"`
	TurnDetection *realtimeTurnDetection `json:"turn_detection"`
}

type realtimeItem struct {
	Type      string         `json:"type"`
	Role      string         `json:"role,omitzero"`
	CallID    string         `json:"call_id,omitzero"`
	Name      string         `json:"name,omitzero"`
	Arguments string         `json:"arguments,omitzero"`
	Output    string         `json:"output,omitzero"`
	Content   []realtimePart `json:"content,omitzero"`
}

type realtimePart struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

type realtimeResponse struct {
	ID     string         `json:"id"`
	Status string         `json:"status"`
	Output []realtimeItem `json:"output"`
	Usage  *realtimeUsage `json:"usage"`
}

type realtimeUsage struct {
	Input  int64 `json:"input_tokens"`
	Output int64 `json:"output_tokens"`
	Total  int64 `json:"total_tokens"`
}

type realtimeError struct {
	Code    string `json:"code"`
	EventID string `json:"event_id"`
	Message string `json:"message"`
}

func (e *realtimeError) portable() *genai.RealtimeError {
	return &genai.RealtimeError{Code: e.Code, EventID: e.EventID, Message: "Alibaba realtime rejected an operation"}
}
