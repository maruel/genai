// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the websocketrecord package.

package websocketrecord

import (
	"bytes"
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/coder/websocket"
)

func TestNew(t *testing.T) {
	t.Parallel()

	t.Run("discard", func(t *testing.T) {
		t.Parallel()

		path := filepath.Join(t.TempDir(), "test")
		rec := newRecorder(t, path, echoServer(t))
		recordMessages(t, rec.WSURL())
		if err := rec.Discard(); err != nil {
			t.Fatal(err)
		}
		if _, err := os.Stat(path + ".ndjson"); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("fixture remains: %v", err)
		}
		rec2, err := New(path)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := rec2.Close(); err != nil {
				t.Error(err)
			}
		})
		if rec2.IsReplay() {
			t.Fatal("discarded fixture replayed")
		}
	})
	t.Run("base URL keeps the dialed path", func(t *testing.T) {
		t.Parallel()

		// The caller passes the base URL it gives the client, not the endpoint: the
		// proxy appends what the client dialed.
		var got []string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			got = append(got, r.URL.Path)
			c, err := websocket.Accept(w, r, nil)
			if err != nil {
				return
			}
			defer func() { _ = c.CloseNow() }()
			ctx, cancel := context.WithCancel(r.Context())
			defer cancel()
			for {
				typ, data, err := c.Read(ctx)
				if err != nil {
					return
				}
				if err := c.Write(ctx, typ, data); err != nil {
					return
				}
			}
		}))
		t.Cleanup(srv.Close)
		rec := newRecorder(t, filepath.Join(t.TempDir(), "test"), srv.URL+"/v1")
		t.Cleanup(func() {
			if err := rec.Close(); err != nil {
				t.Error(err)
			}
		})
		recordMessages(t, rec.WSURL()+"/responses")
		if len(got) != 1 || got[0] != "/v1/responses" {
			t.Fatalf("upstream paths: %q", got)
		}
	})
	t.Run("empty fixture is kept", func(t *testing.T) {
		t.Parallel()

		// A fixture is numbered by the call that created it, so a session that
		// exchanged no frame must leave an empty file: removing it shifts every
		// later number.
		path := filepath.Join(t.TempDir(), "test")
		rec, err := New(path)
		if err != nil {
			t.Fatal(err)
		}
		if err := rec.Start(echoServer(t)); err != nil {
			t.Fatal(err)
		}
		if err := rec.Close(); err != nil {
			t.Fatal(err)
		}
		if _, err := os.Stat(path + ".ndjson"); err != nil {
			t.Fatalf("empty fixture was removed: %v", err)
		}
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()

		for name, data := range map[string]string{
			"invalid_json":       "not json\n",
			"invalid_direction":  `{"dir":"?","msg":"x"}` + "\n",
			"invalid_type":       `{"dir":">","type":"other","msg":"x"}` + "\n",
			"text_with_data":     `{"dir":">","msg":"x","data":"AQ=="}` + "\n",
			"binary_with_text":   `{"dir":">","type":"binary","msg":"x"}` + "\n",
			"client_close":       `{"dir":">","type":"close","code":1000}` + "\n",
			"close_without_code": `{"dir":"<","type":"close","reason":"x"}` + "\n",
			"text_with_code":     `{"dir":"<","msg":"x","code":1000}` + "\n",
			"line_after_close":   `{"dir":"<","type":"close","code":1008}` + "\n" + `{"dir":"<","msg":"x"}` + "\n",
		} {
			t.Run(name, func(t *testing.T) {
				t.Parallel()

				path := filepath.Join(t.TempDir(), "test")
				if err := os.WriteFile(path+".ndjson", []byte(data), 0o600); err != nil {
					t.Fatal(err)
				}
				if _, err := New(path); err == nil {
					t.Fatal("expected error")
				}
			})
		}
	})
}

func TestRecorder(t *testing.T) {
	t.Parallel()

	t.Run("valid", func(t *testing.T) {
		t.Parallel()

		t.Run("text_and_binary", func(t *testing.T) {
			t.Parallel()

			path := filepath.Join(t.TempDir(), "test")
			rec := newRecorder(t, path, echoServer(t))
			recordMessages(t, rec.WSURL())
			if err := rec.Close(); err != nil {
				t.Fatal(err)
			}

			rec2, err := New(path)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() {
				if err := rec2.Close(); err != nil {
					t.Error(err)
				}
			})
			if !rec2.IsReplay() {
				t.Fatal("expected replay mode")
			}
			if err := rec2.Start(""); err != nil {
				t.Fatal(err)
			}
			replayMessages(t, rec2.WSURL())
		})
		t.Run("upstream_close_reason", func(t *testing.T) {
			t.Parallel()

			// A provider that ends the session with a status and a reason, as Gemini
			// does when prepayment credits run out.
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				c, err := websocket.Accept(w, r, nil)
				if err != nil {
					return
				}
				_ = c.Close(websocket.StatusInternalError, "Your prepayment credits are depleted")
			}))
			t.Cleanup(srv.Close)
			assertClose := func(t *testing.T, url string) {
				c, _, err := websocket.Dial(t.Context(), url, nil) //nolint:bodyclose // coder/websocket owns the response body.
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { _ = c.CloseNow() })
				_, _, err = c.Read(t.Context())
				if ce, ok := errors.AsType[websocket.CloseError](err); !ok || ce.Code != websocket.StatusInternalError || ce.Reason != "Your prepayment credits are depleted" {
					t.Fatalf("Read() = %v, want the upstream close", err)
				}
			}
			path := filepath.Join(t.TempDir(), "test")
			rec := newRecorder(t, path, "ws"+strings.TrimPrefix(srv.URL, "http"))
			assertClose(t, rec.WSURL())
			if err := rec.Close(); err != nil {
				t.Fatal(err)
			}
			replay := newRecorder(t, path, "")
			t.Cleanup(func() {
				if err := replay.Close(); err != nil {
					t.Error(err)
				}
			})
			if !replay.IsReplay() {
				t.Fatal("expected replay mode")
			}
			assertClose(t, replay.WSURL())
		})
		t.Run("skip", func(t *testing.T) {
			t.Parallel()

			// A keepalive the server never answers stays out of the fixture, and
			// replay accepts any number of them.
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				c, err := websocket.Accept(w, r, nil)
				if err != nil {
					return
				}
				defer func() { _ = c.CloseNow() }()
				for {
					typ, data, err := c.Read(r.Context())
					if err != nil {
						return
					}
					if string(data) != "ping" {
						if err := c.Write(r.Context(), typ, data); err != nil {
							return
						}
					}
				}
			}))
			t.Cleanup(srv.Close)
			skip := func(_ websocket.MessageType, data []byte) bool { return string(data) == "ping" }
			exchange := func(t *testing.T, url string, pings int) {
				c, _, err := websocket.Dial(t.Context(), url, nil) //nolint:bodyclose // coder/websocket owns the response body.
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { _ = c.CloseNow() })
				for range pings {
					if err := c.Write(t.Context(), websocket.MessageText, []byte("ping")); err != nil {
						t.Fatal(err)
					}
				}
				if err := c.Write(t.Context(), websocket.MessageText, []byte("hello")); err != nil {
					t.Fatal(err)
				}
				if _, data, err := c.Read(t.Context()); err != nil || string(data) != "hello" {
					t.Fatalf("Read() = %q, %v", data, err)
				}
			}
			path := filepath.Join(t.TempDir(), "test")
			rec, err := New(path)
			if err != nil {
				t.Fatal(err)
			}
			rec.Skip = skip
			if err := rec.Start("ws" + strings.TrimPrefix(srv.URL, "http")); err != nil {
				t.Fatal(err)
			}
			exchange(t, rec.WSURL(), 1)
			if err := rec.Close(); err != nil {
				t.Fatal(err)
			}
			data, err := os.ReadFile(path + ".ndjson") //nolint:gosec // Test-owned path.
			if err != nil {
				t.Fatal(err)
			}
			if lines := strings.Split(strings.TrimSpace(string(data)), "\n"); len(lines) != 2 || lines[0] != `{"dir":">","msg":"hello"}` || lines[1] != `{"dir":"<","msg":"hello"}` {
				t.Fatalf("fixture:\n%s", data)
			}
			replay, err := New(path)
			if err != nil {
				t.Fatal(err)
			}
			replay.Skip = skip
			t.Cleanup(func() {
				if err := replay.Close(); err != nil {
					t.Error(err)
				}
			})
			if err := replay.Start(""); err != nil {
				t.Fatal(err)
			}
			exchange(t, replay.WSURL(), 3)
		})
		t.Run("client_close", func(t *testing.T) {
			t.Parallel()

			// The server echoes a client's close; the fixture must not hold it, or a
			// replay would depend on which side closed first.
			path := filepath.Join(t.TempDir(), "test")
			rec := newRecorder(t, path, echoServer(t))
			c, _, err := websocket.Dial(t.Context(), rec.WSURL(), nil) //nolint:bodyclose // coder/websocket owns the response body.
			if err != nil {
				t.Fatal(err)
			}
			if err := c.Close(websocket.StatusNormalClosure, "bye"); err != nil {
				t.Fatal(err)
			}
			if err := rec.Close(); err != nil {
				t.Fatal(err)
			}
			data, err := os.ReadFile(path + ".ndjson") //nolint:gosec // Test-owned path.
			if err != nil {
				t.Fatal(err)
			}
			if len(data) != 0 {
				t.Fatalf("fixture:\n%s", data)
			}
		})
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()

		t.Run("start_target", func(t *testing.T) {
			t.Parallel()

			rec, err := New(filepath.Join(t.TempDir(), "test"))
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() {
				if err := rec.Close(); err != nil {
					t.Error(err)
				}
			})
			if rec.URL() != "" || rec.WSURL() != "" {
				t.Fatal("URL before Start")
			}
			for _, target := range []string{"", "ftp://example.com", "ws://", "example.com"} {
				if err := rec.Start(target); err == nil {
					t.Fatalf("accepted target %q", target)
				}
			}
		})
		t.Run("mismatch", func(t *testing.T) {
			t.Parallel()

			path := filepath.Join(t.TempDir(), "test")
			rec := newRecorder(t, path, echoServer(t))
			recordMessages(t, rec.WSURL())
			if err := rec.Close(); err != nil {
				t.Fatal(err)
			}

			rec2, err := New(path)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() {
				if err := rec2.Close(); err != nil {
					t.Error(err)
				}
			})
			if err := rec2.Start(""); err != nil {
				t.Fatal(err)
			}
			c, _, err := websocket.Dial(t.Context(), rec2.WSURL(), &websocket.DialOptions{}) //nolint:bodyclose // coder/websocket owns the response body.
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = c.CloseNow() })
			if err := c.Write(t.Context(), websocket.MessageText, []byte("wrong")); err != nil {
				t.Fatal(err)
			}
			if _, _, err := c.Read(t.Context()); websocket.CloseStatus(err) != websocket.StatusPolicyViolation {
				t.Fatalf("Read() = %v, want policy violation", err)
			}
		})
	})
}

// newRecorder returns a recorder started towards target. Call Close or Discard
// once to stop it and write or drop the fixture.
func newRecorder(t *testing.T, path, target string) *Recorder {
	rec, err := New(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := rec.Start(target); err != nil {
		t.Fatal(err)
	}
	return rec
}

func recordMessages(t *testing.T, endpoint string) {
	c, _, err := websocket.Dial(t.Context(), endpoint, &websocket.DialOptions{}) //nolint:bodyclose // coder/websocket owns the response body.
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = c.CloseNow() })
	for _, msg := range []struct {
		typ  websocket.MessageType
		data []byte
	}{
		{websocket.MessageText, []byte("hello")},
		{websocket.MessageBinary, []byte{0, 1, 2, 255}},
	} {
		if err := c.Write(t.Context(), msg.typ, msg.data); err != nil {
			t.Fatal(err)
		}
		typ, data, err := c.Read(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		if typ != msg.typ || !bytes.Equal(data, msg.data) {
			t.Fatalf("echo %v %v", typ, data)
		}
	}
	_ = c.CloseNow()
}

func replayMessages(t *testing.T, endpoint string) {
	c, _, err := websocket.Dial(t.Context(), endpoint, &websocket.DialOptions{}) //nolint:bodyclose // coder/websocket owns the response body.
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = c.CloseNow() })
	for _, msg := range []struct {
		typ  websocket.MessageType
		data []byte
	}{
		{websocket.MessageText, []byte("hello")},
		{websocket.MessageBinary, []byte{0, 1, 2, 255}},
	} {
		if err := c.Write(t.Context(), msg.typ, msg.data); err != nil {
			t.Fatal(err)
		}
		typ, data, err := c.Read(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		if typ != msg.typ || !bytes.Equal(data, msg.data) {
			t.Fatalf("replay %v %v", typ, data)
		}
	}
}

func echoServer(t *testing.T) string {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := websocket.Accept(w, r, &websocket.AcceptOptions{InsecureSkipVerify: true})
		if err != nil {
			t.Error(err)
			return
		}
		defer func() { _ = c.CloseNow() }()
		ctx, cancel := context.WithCancel(r.Context())
		defer cancel()
		for {
			typ, data, err := c.Read(ctx)
			if err != nil {
				return
			}
			if err := c.Write(ctx, typ, data); err != nil {
				return
			}
		}
	}))
	t.Cleanup(srv.Close)
	return "ws" + strings.TrimPrefix(srv.URL, "http")
}
