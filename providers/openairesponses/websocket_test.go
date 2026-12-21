// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for websocket.go

package openairesponses

import (
	"encoding/json/v2"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/coder/websocket"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/internal/internaltest"
	"github.com/maruel/genai/internal/myrecorder"
	"github.com/maruel/genai/websocketrecord"
)

func TestWebSocketConn(t *testing.T) {
	t.Parallel()

	t.Run("Embed", func(t *testing.T) {
		t.Parallel()

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method != http.MethodPost || r.URL.Path != "/embeddings" {
				t.Errorf("request %s %s", r.Method, r.URL.Path)
			}
			var in embeddingWireRequest
			if err := json.UnmarshalRead(r.Body, &in); err != nil {
				t.Error(err)
			}
			if in.Model != "text-embedding-3-small" || !slices.Equal(in.Input, []string{"hello"}) {
				t.Errorf("request %+v", in)
			}
			w.Header().Set("Content-Type", "application/json")
			if _, err := w.Write([]byte(`{"model":"text-embedding-3-small","data":[{"index":0,"embedding":"AAAAQAAAQMA="}],"usage":{"prompt_tokens":7,"total_tokens":7}}`)); err != nil {
				t.Error(err)
			}
		}))
		t.Cleanup(srv.Close)
		c, err := New(t.Context(), genai.ProviderOptionAPIKey("test"), genai.ProviderOptionModel("text-embedding-3-small"))
		if err != nil {
			t.Fatal(err)
		}
		internaltest.CleanupCloser(t, c)
		c.shared.BaseURL = srv.URL
		w := WebSocketConn{client: c}
		var p genai.Provider = &w
		if !p.Capabilities().Embed {
			t.Fatal("wrapper hid embedding implementation")
		}

		out, err := p.Embed(t.Context(), &genai.EmbeddingRequest{Inputs: []genai.Request{{Text: "hello"}}})
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Embeddings[0], []float32{2, -3}) || out.Usage.InputTokens != 7 {
			t.Fatalf("response %+v", out)
		}
	})
	newClient := func(t *testing.T, model string) *Client {
		c := &Client{
			impl: base.Provider[*ErrorResponse, *Response, *Response, ResponseStreamChunkResponse]{
				ProviderBase: base.ProviderBase[*ErrorResponse]{Model: model},
			},
		}
		internaltest.CleanupCloser(t, c)
		return c
	}

	t.Run("WebSocket", func(t *testing.T) {
		t.Parallel()

		path := filepath.Join(t.TempDir(), "test")
		rec, err := websocketrecord.New(path)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := rec.Close(); err != nil {
				t.Error(err)
			}
		})
		if err := rec.Start(startEchoServer(t)); err != nil {
			t.Fatal(err)
		}
		c, err := makeTestClient(t, "gpt-6-luna")
		if err != nil {
			t.Fatal(err)
		}
		c.baseURL = rec.URL()
		w, err := c.WebSocket(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		if err := w.Close(); err != nil {
			t.Fatal(err)
		}
	})

	t.Run("Smoke", func(t *testing.T) {
		t.Parallel()

		rec, err := websocketrecord.New("testdata/TestWebSocketConn/Smoke")
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			var err error
			if t.Failed() {
				err = rec.Discard()
			} else {
				err = rec.Close()
			}
			if err != nil {
				t.Error(err)
			}
		})

		model := "gpt-6-luna"
		if v := os.Getenv("WS_MODEL"); v != "" {
			model = v
		}
		c, err := makeTestClient(t, model)
		if err != nil {
			t.Fatal(err)
		}
		target := ""
		if !rec.IsReplay() {
			if internaltest.RecordMode(t) != myrecorder.ModeFailureOnly || os.Getenv("OPENAI_API_KEY") == "" {
				t.Skip("set RECORD=failure_only and OPENAI_API_KEY to record")
			}
			target = "wss://api.openai.com/v1/responses"
		}
		if err := rec.Start(target); err != nil {
			t.Fatal(err)
		}
		conn, _, err := websocket.Dial(t.Context(), rec.WSURL(), &websocket.DialOptions{ //nolint:bodyclose // coder/websocket owns the response body.
			HTTPClient: &c.impl.Client,
		})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = conn.CloseNow() })

		// Each turn sends a response.create and waits for the terminal event.
		var prevID string
		texts := []string{
			"Say hello in exactly 3 words.",
			"Now count from 1 to 3.",
			"Good, now say goodbye in exactly 2 words.",
		}
		for i, text := range texts {
			req := fmt.Sprintf(`{"type":"response.create","model":%q,"input":[{"type":"message","role":"user","content":[{"type":"input_text","text":%q}]}],"store":false%s}`,
				model, text, prevIDStr(prevID))
			if err := conn.Write(t.Context(), websocket.MessageText, []byte(req)); err != nil {
				t.Fatal(err)
			}
			prevID = ""
			for {
				typ, data, err := conn.Read(t.Context())
				if err != nil {
					t.Fatal(err)
				}
				if typ != websocket.MessageText {
					t.Fatalf("message type %v", typ)
				}
				var evt struct {
					Type     string `json:"type"`
					Response struct {
						ID string `json:"id"`
					} `json:"response"`
				}
				if err := json.Unmarshal(data, &evt); err != nil {
					t.Fatal(err)
				}
				if evt.Response.ID != "" {
					prevID = evt.Response.ID
				}
				if evt.Type == "response.completed" || evt.Type == "response.failed" {
					t.Logf("Turn %d: %s (id=%s)", i+1, evt.Type, prevID)
					break
				}
			}
		}
	})

	t.Run("Smoke_Local", func(t *testing.T) {
		t.Parallel()

		// Self-contained test with a local echo server. Verifies the full
		// record→replay flow without any network dependency.
		target := startEchoServer(t)
		path := filepath.Join(t.TempDir(), "smoke")

		rec, err := websocketrecord.New(path)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := rec.Close(); err != nil {
				t.Error(err)
			}
		})
		if err := rec.Start(target); err != nil {
			t.Fatal(err)
		}
		conn := dialProxy(t, rec.WSURL())
		runEchoTurns(t, conn)
		_ = conn.CloseNow()
		if err := rec.Close(); err != nil {
			t.Fatal(err)
		}

		rec2, err := websocketrecord.New(path)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := rec2.Close(); err != nil {
				t.Error(err)
			}
		})
		if !rec2.IsReplay() {
			t.Fatal("expected replay mode after recording")
		}
		if err := rec2.Start(""); err != nil {
			t.Fatal(err)
		}
		conn2 := dialProxy(t, rec2.WSURL())
		runEchoTurns(t, conn2)
	})

	t.Run("buildRequest", func(t *testing.T) {
		t.Parallel()

		w := &WebSocketConn{client: newClient(t, "gpt-6-luna")}
		msgs := genai.Messages{genai.NewTextMessage("Hello")}
		req, err := w.buildRequest(msgs)
		if err != nil {
			t.Fatal(err)
		}
		if req.Type != "response.create" {
			t.Errorf("Type = %q, want %q", req.Type, "response.create")
		}
		if req.Model != "gpt-6-luna" {
			t.Errorf("Model = %q, want %q", req.Model, "gpt-6-luna")
		}
		if req.PreviousResponseID != "" {
			t.Errorf("PreviousResponseID = %q, want empty", req.PreviousResponseID)
		}
	})

	t.Run("buildRequest_with_meta", func(t *testing.T) {
		t.Parallel()

		w := &WebSocketConn{client: newClient(t, "gpt-6-luna")}
		msgs := genai.Messages{
			genai.NewTextMessage("Hello"),
			{Replies: []genai.Reply{
				{Text: "Hi"},
				{Opaque: map[string]any{
					opaqueResponseID: "resp_prev",
					opaqueSentMsgs:   float64(2),
				}},
			}},
			genai.NewTextMessage("Continue"),
		}
		req, err := w.buildRequest(msgs)
		if err != nil {
			t.Fatal(err)
		}
		if req.PreviousResponseID != "resp_prev" {
			t.Errorf("PreviousResponseID = %q, want %q", req.PreviousResponseID, "resp_prev")
		}
		// Should only contain the delta (msg #2: the "Continue" message).
		if len(req.Input) != 1 {
			t.Errorf("got %d input messages, want 1 (delta only)", len(req.Input))
		}
	})

	t.Run("buildRequest_user_override", func(t *testing.T) {
		t.Parallel()

		w := &WebSocketConn{client: newClient(t, "gpt-6-luna")}
		msgs := genai.Messages{
			genai.NewTextMessage("Hello"),
			{Replies: []genai.Reply{{Opaque: map[string]any{
				opaqueResponseID: "resp_auto",
				opaqueSentMsgs:   float64(2),
			}}}},
			genai.NewTextMessage("Continue"),
		}
		req, err := w.buildRequest(msgs, &GenOptionText{PreviousResponseID: "resp_manual"})
		if err != nil {
			t.Fatal(err)
		}
		if req.PreviousResponseID != "resp_manual" {
			t.Errorf("PreviousResponseID = %q, want %q (user override)", req.PreviousResponseID, "resp_manual")
		}
	})

	t.Run("name", func(t *testing.T) {
		t.Parallel()

		c := &Client{}
		internaltest.CleanupCloser(t, c)
		w := &WebSocketConn{client: c}
		if got := w.Name(); got != "openairesponses" {
			t.Errorf("Name() = %q, want %q", got, "openairesponses")
		}
	})

	t.Run("capabilities", func(t *testing.T) {
		t.Parallel()

		c, err := New(t.Context(), genai.ProviderOptionAPIKey("test"))
		if err != nil {
			t.Fatal(err)
		}
		internaltest.CleanupCloser(t, c)
		w := &WebSocketConn{client: c}
		caps := w.Capabilities()
		if caps.GenAsync {
			t.Error("should not report GenAsync")
		}
		if caps.Caching {
			t.Error("should not report Caching")
		}
	})

	t.Run("close", func(t *testing.T) {
		t.Parallel()

		w := &WebSocketConn{}
		if err := w.Close(); err != nil {
			t.Errorf("Close() on nil connection: %v", err)
		}
	})

	t.Run("http_client", func(t *testing.T) {
		t.Parallel()

		c := &Client{}
		internaltest.CleanupCloser(t, c)
		w := &WebSocketConn{client: c}
		if got, want := w.HTTPClient(), c.HTTPClient(); got != want {
			t.Errorf("HTTPClient() = %v, want %v", got, want)
		}
	})

	t.Run("Lane", func(t *testing.T) {
		t.Parallel()

		srv := httptest.NewServer(http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
			if got := r.Header.Get("Openai-Beta"); got != "" {
				t.Errorf("unexpected OpenAI-Beta header %q", got)
			}
			ws, err := websocket.Accept(rw, r, nil)
			if err != nil {
				t.Error(err)
				return
			}
			defer func() { _ = ws.CloseNow() }()

			// Read both concurrent response.create requests before interleaving frames.
			seen := make(map[string]struct{}, 2)
			for len(seen) < 2 {
				_, data, err := ws.Read(r.Context())
				if err != nil {
					t.Error(err)
					return
				}
				var req struct {
					Type     string `json:"type"`
					StreamID string `json:"stream_id"`
				}
				if err := json.Unmarshal(data, &req); err != nil {
					t.Error(err)
					return
				}
				if req.Type != string(WSClientEventResponseCreate) || req.StreamID == "" {
					t.Errorf("unexpected request: %s", data)
					return
				}
				seen[req.StreamID] = struct{}{}
			}

			frames := []string{
				`{"type":"response.created","stream_id":"lane-a","response":{"id":"resp_a","status":"in_progress"}}`,
				`{"type":"response.created","stream_id":"lane-b","response":{"id":"resp_b","status":"in_progress"}}`,
				`{"type":"response.output_text.delta","stream_id":"lane-b","delta":"B1"}`,
				`{"type":"response.output_text.delta","stream_id":"lane-a","delta":"A1"}`,
				`{"type":"response.output_text.delta","stream_id":"lane-b","delta":"-B2"}`,
				`{"type":"response.output_text.delta","stream_id":"lane-a","delta":"-A2"}`,
				`{"type":"response.completed","stream_id":"lane-a","response":{"id":"resp_a","status":"completed","usage":{"input_tokens":1,"output_tokens":2,"total_tokens":3}}}`,
				`{"type":"response.completed","stream_id":"lane-b","response":{"id":"resp_b","status":"completed","usage":{"input_tokens":4,"output_tokens":5,"total_tokens":9}}}`,
			}
			for _, f := range frames {
				if err := ws.Write(r.Context(), websocket.MessageText, []byte(f)); err != nil {
					t.Error(err)
					return
				}
			}
		}))
		t.Cleanup(srv.Close)

		c, err := makeTestClient(t, "gpt-6-luna")
		if err != nil {
			t.Fatal(err)
		}
		c.baseURL = srv.URL
		w, err := c.WebSocket(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = w.Close() })

		if _, err := w.Lane(""); err == nil {
			t.Fatal("expected error for empty stream_id")
		}
		if _, err := w.Lane("bad space"); err == nil {
			t.Fatal("expected error for invalid stream_id")
		}

		laneA, err := w.Lane("lane-a")
		if err != nil {
			t.Fatal(err)
		}
		if laneA.StreamID() != "lane-a" {
			t.Fatalf("StreamID() = %q, want %q", laneA.StreamID(), "lane-a")
		}
		if _, err := w.Lane("lane-a"); err == nil {
			t.Fatal("expected error for duplicate stream_id")
		}
		laneB, err := w.Lane("lane-b")
		if err != nil {
			t.Fatal(err)
		}

		var resA, resB genai.Result
		var errA, errB error
		var wg sync.WaitGroup
		wg.Go(func() {
			resA, errA = laneA.GenSync(t.Context(), genai.Messages{genai.NewTextMessage("hello A")})
		})
		wg.Go(func() {
			resB, errB = laneB.GenSync(t.Context(), genai.Messages{genai.NewTextMessage("hello B")})
		})
		wg.Wait()

		if errA != nil {
			t.Fatalf("lane-a failed: %v", errA)
		}
		if errB != nil {
			t.Fatalf("lane-b failed: %v", errB)
		}
		if got := resA.String(); got != "A1-A2" {
			t.Errorf("lane-a text = %q, want %q", got, "A1-A2")
		}
		if got := resB.String(); got != "B1-B2" {
			t.Errorf("lane-b text = %q, want %q", got, "B1-B2")
		}
		if err := laneA.Close(); err != nil {
			t.Fatal(err)
		}
		if _, err := laneA.RecvRaw(t.Context()); err == nil {
			t.Fatal("expected error reading from closed lane")
		}
		if err := laneB.Close(); err != nil {
			t.Fatal(err)
		}
	})

	t.Run("Steer", func(t *testing.T) {
		t.Parallel()

		t.Run("successor", func(t *testing.T) {
			t.Parallel()

			steerReceived := make(chan WSSteerRequest, 1)
			srv := httptest.NewServer(http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
				ws, err := websocket.Accept(rw, r, nil)
				if err != nil {
					t.Error(err)
					return
				}
				defer func() { _ = ws.CloseNow() }()

				// Read initial response.create.
				if _, _, err := ws.Read(r.Context()); err != nil {
					t.Error(err)
					return
				}
				for _, f := range []string{
					`{"type":"response.created","stream_id":"steer-lane","response":{"id":"resp_1","status":"in_progress"}}`,
					`{"type":"response.output_text.delta","stream_id":"steer-lane","delta":"initial "}`,
				} {
					if err := ws.Write(r.Context(), websocket.MessageText, []byte(f)); err != nil {
						t.Error(err)
						return
					}
				}

				// Wait for mid-flight response.steer.
				_, data, err := ws.Read(r.Context())
				if err != nil {
					t.Error(err)
					return
				}
				var steer WSSteerRequest
				if err := json.Unmarshal(data, &steer, json.RejectUnknownMembers(true)); err != nil {
					t.Errorf("decode steer: %v; raw=%s", err, data)
					return
				}
				steerReceived <- steer

				// Emit accepted, steered incomplete, then successor response.
				for _, f := range []string{
					`{"type":"response.steer.accepted","stream_id":"steer-lane","sequence_number":2,"steer":{"id":"steer_1","previous_response_id":"resp_1"}}`,
					`{"type":"response.incomplete","stream_id":"steer-lane","response":{"id":"resp_1","status":"incomplete","incomplete_details":{"reason":"steered"}}}`,
					`{"type":"response.created","stream_id":"steer-lane","response":{"id":"resp_2","status":"in_progress"}}`,
					`{"type":"response.output_text.delta","stream_id":"steer-lane","delta":"steered"}`,
					`{"type":"response.completed","stream_id":"steer-lane","response":{"id":"resp_2","status":"completed","usage":{"input_tokens":5,"output_tokens":3,"total_tokens":8}}}`,
				} {
					if err := ws.Write(r.Context(), websocket.MessageText, []byte(f)); err != nil {
						t.Error(err)
						return
					}
				}
			}))
			t.Cleanup(srv.Close)

			c, err := makeTestClient(t, "gpt-6-luna")
			if err != nil {
				t.Fatal(err)
			}
			c.baseURL = srv.URL
			w, err := c.WebSocket(t.Context())
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = w.Close() })

			lane, err := w.Lane("steer-lane")
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = lane.Close() })

			fragments, finish := lane.GenStream(t.Context(), genai.Messages{genai.NewTextMessage("start")})
			steered := false
			for f := range fragments {
				if !steered && f.Text == "initial " {
					steered = true
					if err := lane.Steer(t.Context(), "", genai.Messages{genai.NewTextMessage("change course")}); err != nil {
						t.Fatalf("Steer: %v", err)
					}
				}
			}
			res, err := finish()
			if err != nil {
				t.Fatalf("GenStream finish: %v", err)
			}
			if got := res.String(); got != "initial steered" {
				t.Errorf("text = %q, want %q", got, "initial steered")
			}
			if res.Usage.FinishReason != genai.FinishedStop {
				t.Errorf("FinishReason = %q, want %q", res.Usage.FinishReason, genai.FinishedStop)
			}
			_, respID := findPrevMeta(genai.Messages{{Replies: res.Replies}})
			if respID != "resp_2" {
				t.Errorf("opaque response_id = %q, want %q", respID, "resp_2")
			}
			gotSteer := <-steerReceived
			if gotSteer.Type != WSClientEventResponseSteer || gotSteer.PreviousResponseID != "resp_1" || len(gotSteer.Input.Items) != 1 {
				t.Fatalf("unexpected steer payload: %+v", gotSteer)
			}
		})

		t.Run("pending_and_failed", func(t *testing.T) {
			t.Parallel()

			srv := httptest.NewServer(http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
				ws, err := websocket.Accept(rw, r, nil)
				if err != nil {
					t.Error(err)
					return
				}
				defer func() { _ = ws.CloseNow() }()

				// First request: non-fatal steer.failed followed by completed, then steer.pending.
				if _, _, err := ws.Read(r.Context()); err != nil {
					t.Error(err)
					return
				}
				for _, f := range []string{
					`{"type":"response.created","response":{"id":"resp_1","status":"in_progress"}}`,
					`{"type":"response.steer.failed","sequence_number":1,"steer":{"id":"steer_bad","previous_response_id":"resp_1","input":"oops"},"error":{"type":"invalid_request_error","code":"response_not_active","message":"not active"}}`,
					`{"type":"response.output_text.delta","delta":"ok"}`,
					`{"type":"response.completed","response":{"id":"resp_1","status":"completed"}}`,
					`{"type":"response.steer.pending","sequence_number":4,"reason":"waiting_for_required_input","steer":{"id":"steer_2","previous_response_id":"resp_1"},"required_input":[{"type":"function_call_output","call_id":"call_1","name":"lookup"}]}`,
				} {
					if err := ws.Write(r.Context(), websocket.MessageText, []byte(f)); err != nil {
						t.Error(err)
						return
					}
				}

				// Second request: steered incomplete followed by fatal successor_creation_failed.
				if _, _, err := ws.Read(r.Context()); err != nil {
					t.Error(err)
					return
				}
				for _, f := range []string{
					`{"type":"response.created","response":{"id":"resp_2","status":"in_progress"}}`,
					`{"type":"response.incomplete","response":{"id":"resp_2","status":"incomplete","incomplete_details":{"reason":"steered"}}}`,
					`{"type":"response.steer.failed","sequence_number":2,"steer":{"id":"steer_3","previous_response_id":"resp_2","input":"retry"},"error":{"type":"invalid_request_error","code":"successor_creation_failed","message":"boom"}}`,
				} {
					if err := ws.Write(r.Context(), websocket.MessageText, []byte(f)); err != nil {
						t.Error(err)
						return
					}
				}
			}))
			t.Cleanup(srv.Close)

			c, err := makeTestClient(t, "gpt-6-luna")
			if err != nil {
				t.Fatal(err)
			}
			c.baseURL = srv.URL
			w, err := c.WebSocket(t.Context())
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = w.Close() })

			res, err := w.GenSync(t.Context(), genai.Messages{genai.NewTextMessage("turn 1")})
			if err != nil {
				t.Fatalf("turn 1 failed: %v", err)
			}
			if res.String() != "ok" {
				t.Fatalf("turn 1 text = %q, want %q", res.String(), "ok")
			}
			pending, err := w.RecvRaw(t.Context())
			if err != nil {
				t.Fatalf("RecvRaw pending: %v", err)
			}
			if pending.Type != ResponseSteerPending || pending.Reason != SteerPendingWaitingForRequiredInput || len(pending.RequiredInput) != 1 || pending.RequiredInput[0].CallID != "call_1" {
				t.Fatalf("unexpected pending event: %+v", pending)
			}

			_, err = w.GenSync(t.Context(), genai.Messages{genai.NewTextMessage("turn 2")})
			if err == nil || !strings.Contains(err.Error(), string(SteerErrorSuccessorCreationFailed)) {
				t.Fatalf("turn 2 err = %v, want successor_creation_failed", err)
			}
		})

		t.Run("validation", func(t *testing.T) {
			t.Parallel()

			w := &WebSocketConn{}
			if err := w.SteerRaw(t.Context(), nil); err == nil {
				t.Error("expected error for nil steer request")
			}
			if err := w.SteerRaw(t.Context(), &WSSteerRequest{Input: SteerInput{Text: "hi"}}); err == nil {
				t.Error("expected error for empty previous_response_id")
			}
			if err := w.SteerRaw(t.Context(), &WSSteerRequest{PreviousResponseID: "resp_1"}); err == nil {
				t.Error("expected error for empty steer input")
			}
			if err := w.Steer(t.Context(), "resp_1", nil); err == nil {
				t.Error("expected error for empty steer messages")
			}
			if err := w.Steer(t.Context(), "resp_1", genai.Messages{{Replies: []genai.Reply{{Text: "assistant"}}}}); err == nil {
				t.Error("expected error for non-user steer message")
			}
		})
	})

	t.Run("Reconnect", func(t *testing.T) {
		t.Parallel()

		var dials atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
			attempt := dials.Add(1)
			if attempt == 2 {
				http.Error(rw, "temporarily unavailable", http.StatusServiceUnavailable)
				return
			}
			ws, err := websocket.Accept(rw, r, nil)
			if err != nil {
				t.Error(err)
				return
			}
			defer func() { _ = ws.CloseNow() }()

			if _, _, err := ws.Read(r.Context()); err != nil {
				return
			}
			if attempt == 1 {
				// Simulate abrupt peer disconnect mid-flight.
				_ = ws.Close(websocket.StatusInternalError, "dropped")
				return
			}
			for _, f := range []string{
				`{"type":"response.created","response":{"id":"resp_reconnected","status":"in_progress"}}`,
				`{"type":"response.output_text.delta","delta":"recovered"}`,
				`{"type":"response.completed","response":{"id":"resp_reconnected","status":"completed"}}`,
			} {
				if err := ws.Write(r.Context(), websocket.MessageText, []byte(f)); err != nil {
					t.Error(err)
					return
				}
			}
		}))
		t.Cleanup(srv.Close)

		// The default transport would retry the 503 itself and hide it from Recover.
		c, err := makeTestClient(t, "gpt-6-luna", genai.ProviderOptionTransportWrapper(func(http.RoundTripper) http.RoundTripper { return http.DefaultTransport }))
		if err != nil {
			t.Fatal(err)
		}
		c.baseURL = srv.URL
		w, err := c.WebSocket(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = w.Close() })

		if _, err := w.GenSync(t.Context(), genai.Messages{genai.NewTextMessage("before drop")}); err == nil {
			t.Fatal("expected error after peer disconnect")
		}
		// Attempt 2 returns 503, attempt 3 succeeds.
		if err := w.Recover(t.Context(), WebSocketRecoveryOptions{MaxAttempts: 2, RetryDelay: time.Millisecond}); err != nil {
			t.Fatalf("Recover: %v", err)
		}
		res, err := w.GenSync(t.Context(), genai.Messages{genai.NewTextMessage("after reconnect")})
		if err != nil {
			t.Fatalf("GenSync after Recover: %v", err)
		}
		if got := res.String(); got != "recovered" {
			t.Fatalf("text = %q, want %q", got, "recovered")
		}
		// Single-attempt Reconnect also succeeds cleanly.
		if err := w.Reconnect(t.Context()); err != nil {
			t.Fatalf("Reconnect: %v", err)
		}
		if err := w.Recover(t.Context(), WebSocketRecoveryOptions{MaxAttempts: -1}); err == nil {
			t.Fatal("expected error for negative MaxAttempts")
		}
		if err := w.Close(); err != nil {
			t.Fatal(err)
		}
		if err := w.Reconnect(t.Context()); err == nil {
			t.Fatal("expected error reconnecting closed connection")
		}
	})
}

type embeddingWireRequest struct {
	Model string   `json:"model"`
	Input []string `json:"input"`
}

func TestWebSocketSendRaw(t *testing.T) {
	t.Parallel()

	got := make(chan string, 1)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		ws, err := websocket.Accept(w, r, nil)
		if err != nil {
			t.Error(err)
			return
		}
		defer func() { _ = ws.CloseNow() }()
		typ, data, err := ws.Read(r.Context())
		if err != nil {
			t.Error(err)
			return
		}
		if typ != websocket.MessageText {
			t.Errorf("message type %v", typ)
			return
		}
		got <- string(data)
	}))
	t.Cleanup(srv.Close)
	c, err := makeTestClient(t, "gpt-6-luna")
	if err != nil {
		t.Fatal(err)
	}
	c.baseURL = srv.URL
	w, err := c.WebSocket(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = w.Close() })
	if err := w.SendRaw(t.Context(), nil); err == nil {
		t.Fatal("empty raw message accepted")
	}
	const message = `{"type":"response.create","response":{}}`
	if err := w.SendRaw(t.Context(), []byte(message)); err != nil {
		t.Fatal(err)
	}
	select {
	case v := <-got:
		if v != message {
			t.Fatalf("raw message %s", v)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("timeout waiting for raw message")
	}
}

func makeTestClient(t *testing.T, model string, extra ...genai.ProviderOption) (*Client, error) {
	apiKey := os.Getenv("OPENAI_API_KEY")
	if apiKey == "" {
		apiKey = "<insert_api_key_here>"
	}
	opts := []genai.ProviderOption{
		genai.ProviderOptionAPIKey(apiKey),
		genai.ProviderOptionModel(model),
	}
	c, err := New(t.Context(), append(opts, extra...)...)
	if c != nil {
		internaltest.CleanupCloser(t, c)
	}
	return c, err
}

func prevIDStr(id string) string {
	if id == "" {
		return ""
	}
	return fmt.Sprintf(`,"previous_response_id":%q`, id)
}

// startEchoServer starts a local WebSocket server that echoes received
// messages with a prefix, simulating a conversation for testing.
func startEchoServer(t *testing.T) string {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := websocket.Accept(w, r, &websocket.AcceptOptions{InsecureSkipVerify: true})
		if err != nil {
			t.Error(err)
			return
		}
		defer func() { _ = c.CloseNow() }()
		for {
			typ, data, err := c.Read(r.Context())
			if err != nil {
				return
			}
			if err := c.Write(r.Context(), typ, []byte("echo: "+strings.ToUpper(string(data)))); err != nil {
				return
			}
		}
	}))
	t.Cleanup(srv.Close)
	return "ws" + strings.TrimPrefix(srv.URL, "http")
}

func dialProxy(t *testing.T, endpoint string) *websocket.Conn {
	c, _, err := websocket.Dial(t.Context(), endpoint, &websocket.DialOptions{}) //nolint:bodyclose // coder/websocket owns the response body.
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = c.CloseNow() })
	return c
}

func runEchoTurns(t *testing.T, c *websocket.Conn) {
	for i := range 3 {
		req := fmt.Sprintf("turn %d", i+1)
		if err := c.Write(t.Context(), websocket.MessageText, []byte(req)); err != nil {
			t.Fatal(err)
		}
		typ, data, err := c.Read(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		want := "echo: " + strings.ToUpper(req)
		if typ != websocket.MessageText || string(data) != want {
			t.Fatalf("replay turn %d: %v %q, want %q", i+1, typ, data, want)
		}
		t.Logf("Turn %d: %s -> %s", i+1, req, data)
	}
}
