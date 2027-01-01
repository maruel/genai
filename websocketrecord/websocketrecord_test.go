// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the websocketrecord package.

package websocketrecord

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"testing/synctest"
	"time"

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
		t.Run("upstream_drop", func(t *testing.T) {
			t.Parallel()

			// A provider that drops the connection without a close frame.
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				c, err := websocket.Accept(w, r, nil)
				if err != nil {
					return
				}
				_ = c.Write(r.Context(), websocket.MessageText, []byte("partial"))
				_ = c.CloseNow()
			}))
			t.Cleanup(srv.Close)
			assertDrop := func(t *testing.T, url string) {
				c, _, err := websocket.Dial(t.Context(), url, nil) //nolint:bodyclose // coder/websocket owns the response body.
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { _ = c.CloseNow() })
				if _, data, err := c.Read(t.Context()); err != nil || string(data) != "partial" {
					t.Fatalf("Read() = %q, %v", data, err)
				}
				_, _, err = c.Read(t.Context())
				if err == nil || websocket.CloseStatus(err) != -1 {
					t.Fatalf("Read() = %v, want a dropped connection", err)
				}
			}
			path := filepath.Join(t.TempDir(), "test")
			rec := newRecorder(t, path, "ws"+strings.TrimPrefix(srv.URL, "http"))
			assertDrop(t, rec.WSURL())
			if err := rec.Close(); err != nil {
				t.Fatal(err)
			}
			b, err := os.ReadFile(path + ".ndjson") //nolint:gosec // Test-owned path.
			if err != nil {
				t.Fatal(err)
			}
			if !strings.HasSuffix(string(b), `{"dir":"<","type":"close","code":1006}`+"\n") {
				t.Fatalf("fixture does not end with an abnormal closure:\n%s", b)
			}
			replay := newRecorder(t, path, "")
			t.Cleanup(func() {
				if err := replay.Close(); err != nil {
					t.Error(err)
				}
			})
			assertDrop(t, replay.WSURL())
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
				// Close waits for clients that stay connected.
				_ = c.CloseNow()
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
		t.Run("client_drops_after_write", func(t *testing.T) {
			t.Parallel()

			// A client that writes then drops the socket without a close handshake
			// leaves its message buffered in the proxy; Close must still record it.
			for range 100 {
				path := filepath.Join(t.TempDir(), "test")
				rec := newRecorder(t, path, echoServer(t))
				c, _, err := websocket.Dial(t.Context(), rec.WSURL(), nil) //nolint:bodyclose // coder/websocket owns the response body.
				if err != nil {
					t.Fatal(err)
				}
				if err := c.Write(t.Context(), websocket.MessageText, []byte("bye")); err != nil {
					t.Fatal(err)
				}
				if err := c.CloseNow(); err != nil {
					t.Fatal(err)
				}
				if err := rec.Close(); err != nil {
					t.Fatal(err)
				}
				data, err := os.ReadFile(path + ".ndjson") //nolint:gosec // Test-owned path.
				if err != nil {
					t.Fatal(err)
				}
				// The upstream echo may or may not precede the drop.
				if first, _, _ := strings.Cut(string(data), "\n"); first != `{"dir":">","msg":"bye"}` {
					t.Fatalf("fixture:\n%s", data)
				}
			}
		})
		t.Run("unread_server_lines", func(t *testing.T) {
			t.Parallel()

			// A client may stop once it sent every client line, such as after the
			// reply it waited for.
			path := filepath.Join(t.TempDir(), "test")
			fixture := `{"dir":">","msg":"hello"}` + "\n" + `{"dir":"<","msg":"hello"}` + "\n" + `{"dir":"<","msg":"unread"}` + "\n"
			if err := os.WriteFile(path+".ndjson", []byte(fixture), 0o600); err != nil {
				t.Fatal(err)
			}
			rec := newRecorder(t, path, "")
			c, _, err := websocket.Dial(t.Context(), rec.WSURL(), nil) //nolint:bodyclose // coder/websocket owns the response body.
			if err != nil {
				t.Fatal(err)
			}
			if err := c.Write(t.Context(), websocket.MessageText, []byte("hello")); err != nil {
				t.Fatal(err)
			}
			if err := c.CloseNow(); err != nil {
				t.Fatal(err)
			}
			if err := rec.Close(); err != nil {
				t.Fatal(err)
			}
		})
		t.Run("Drained", func(t *testing.T) {
			t.Parallel()

			path := filepath.Join(t.TempDir(), "test")
			fixture := `{"dir":">","msg":"one"}` + "\n" + `{"dir":"<","msg":"a"}` + "\n" + `{"dir":"<","msg":"b"}` + "\n" +
				`{"dir":">","msg":"two"}` + "\n" + `{"dir":">","msg":"three"}` + "\n" + `{"dir":"<","msg":"c"}` + "\n"
			if err := os.WriteFile(path+".ndjson", []byte(fixture), 0o600); err != nil {
				t.Fatal(err)
			}
			rec := newRecorder(t, path, "")
			c, _, err := websocket.Dial(t.Context(), rec.WSURL(), nil) //nolint:bodyclose // coder/websocket owns the response body.
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = c.CloseNow() })
			write := func(want string) {
				if err := c.Write(t.Context(), websocket.MessageText, []byte(want)); err != nil {
					t.Fatal(err)
				}
			}
			// The client has read want but asked for nothing more.
			read := func(want string) {
				if _, got, err := c.Read(t.Context()); err != nil || string(got) != want {
					t.Fatalf("Read() = %q, %v; want %q", got, err, want)
				}
				select {
				case <-rec.Drained():
					t.Fatalf("drained before the client read past %q", want)
				default:
				}
			}
			write("one")
			read("a")
			read("b")
			drained := rec.Drained()
			next := make(chan string, 1)
			go func() {
				_, got, err := c.Read(t.Context())
				if err != nil {
					t.Error(err)
				}
				next <- string(got)
			}()
			<-drained
			select {
			case got := <-next:
				t.Fatalf("drained with %q left", got)
			default:
			}
			write("two")
			write("three")
			if got := <-next; got != "c" {
				t.Fatalf("got %q", got)
			}
			select {
			case <-rec.Drained():
				t.Fatal("the previous pause still reports drained")
			default:
			}
			if err := c.CloseNow(); err != nil {
				t.Fatal(err)
			}
			if err := rec.Close(); err != nil {
				t.Fatal(err)
			}
		})
		t.Run("late_pong", func(t *testing.T) {
			t.Parallel()

			// A raw client controls the frame order: its pong follows the close reply.
			path := filepath.Join(t.TempDir(), "test")
			if err := os.WriteFile(path+".ndjson", nil, 0o600); err != nil {
				t.Fatal(err)
			}
			rec := newRecorder(t, path, "")
			req, err := http.NewRequestWithContext(t.Context(), http.MethodGet, rec.URL(), http.NoBody)
			if err != nil {
				t.Fatal(err)
			}
			req.Header.Set("Connection", "Upgrade")
			req.Header.Set("Upgrade", "websocket")
			req.Header.Set("Sec-WebSocket-Version", "13")
			req.Header.Set("Sec-WebSocket-Key", "AAAAAAAAAAAAAAAAAAAAAA==")
			var d net.Dialer
			c, err := d.DialContext(t.Context(), "tcp", req.URL.Host)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = c.Close() })
			if err := req.Write(c); err != nil {
				t.Fatal(err)
			}
			br := bufio.NewReader(c)
			resp, err := http.ReadResponse(br, req) //nolint:bodyclose // The upgraded connection has no body.
			if err != nil {
				t.Fatal(err)
			}
			if resp.StatusCode != http.StatusSwitchingProtocols {
				t.Fatalf("status %d", resp.StatusCode)
			}
			// Client frames carry a mask, here zero.
			if _, err := c.Write([]byte{0x88, 0x82, 0, 0, 0, 0, 0x03, 0xe8}); err != nil {
				t.Fatal(err)
			}
			got, err := io.ReadAll(br)
			if err != nil {
				t.Fatal(err)
			}
			if want := []byte{0x88, 0x02, 0x03, 0xe8}; !bytes.Equal(got, want) {
				t.Fatalf("close reply %x, want %x", got, want)
			}
			// A reset caused by the first pong fails the second one.
			for range 2 {
				if _, err := c.Write([]byte{0x8a, 0x80, 0, 0, 0, 0}); err != nil {
					t.Fatal(err)
				}
			}
			if err := rec.Close(); err != nil {
				t.Fatal(err)
			}
		})
		t.Run("peer_never_closes", func(t *testing.T) {
			t.Parallel()

			path := filepath.Join(t.TempDir(), "test")
			if err := os.WriteFile(path+".ndjson", []byte(`{"dir":"<","msg":"hello"}`+"\n"), 0o600); err != nil {
				t.Fatal(err)
			}
			// The in-memory network lets Close wait in virtual time.
			synctest.Test(t, func(t *testing.T) {
				rec, err := New(path)
				if err != nil {
					t.Fatal(err)
				}
				rec.srv = httptest.NewTestServer(t, http.HandlerFunc(rec.handle))
				hc := rec.srv.Client()
				c, _, err := websocket.Dial(t.Context(), rec.WSURL(), &websocket.DialOptions{HTTPClient: hc}) //nolint:bodyclose // coder/websocket owns the response body.
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { _ = c.CloseNow() })
				if _, got, err := c.Read(t.Context()); err != nil || string(got) != "hello" {
					t.Fatalf("Read() = %q, %v", got, err)
				}
				start := time.Now()
				if err := rec.Close(); err != nil {
					t.Fatal(err)
				}
				if d := time.Since(start); d != drainTimeout {
					t.Fatalf("Close took %s", d)
				}
				if _, _, err := c.Read(t.Context()); err == nil {
					t.Fatal("connection still open after Close")
				}
			})
		})
		t.Run("discard_open_peer", func(t *testing.T) {
			t.Parallel()

			// Discard cancels a recording whose peers are still connected.
			rec := newRecorder(t, filepath.Join(t.TempDir(), "test"), echoServer(t))
			c, _, err := websocket.Dial(t.Context(), rec.WSURL(), nil) //nolint:bodyclose // coder/websocket owns the response body.
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = c.CloseNow() })
			start := time.Now()
			if err := rec.Discard(); err != nil {
				t.Fatal(err)
			}
			if d := time.Since(start); d >= drainTimeout {
				t.Fatalf("Discard took %s", d)
			}
			if _, _, err := c.Read(t.Context()); err == nil {
				t.Fatal("connection still open after Discard")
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
		t.Run("replay", func(t *testing.T) {
			t.Parallel()

			// Fixture lines 1 and 3 are client messages; line 2 answers line 1.
			const fixture = `{"dir":">","msg":"hello"}` + "\n" +
				`{"dir":"<","msg":"hello"}` + "\n" +
				`{"dir":">","type":"binary","data":"AAEC/w=="}` + "\n" +
				`{"dir":"<","msg":"unread"}` + "\n"
			// long differs from its replay at byte 200, so the excerpt truncates both
			// ends.
			long := strings.Repeat("a", 200) + "b" + strings.Repeat("c", 200)
			for _, tc := range []struct {
				name string
				// fixture replaces the shared fixture when set.
				fixture string
				// client drives the replay; nil never connects.
				client func(t *testing.T, c *websocket.Conn)
				want   string
				// stopped is the client close status the error wraps after want.
				stopped websocket.StatusCode
			}{
				{
					name: "mismatch",
					client: func(t *testing.T, c *websocket.Conn) {
						if err := c.Write(t.Context(), websocket.MessageText, []byte("help")); err != nil {
							t.Fatal(err)
						}
						if _, _, err := c.Read(t.Context()); websocket.CloseStatus(err) != websocket.StatusPolicyViolation {
							t.Fatalf("Read() = %v, want policy violation", err)
						}
					},
					want: "websocketrecord: %s:1: client message differs at byte 3:\n" +
						`  want text (5 bytes) "hello"` + "\n" +
						`  got  text (4 bytes) "help"`,
				},
				{
					name: "type_mismatch",
					client: func(t *testing.T, c *websocket.Conn) {
						if err := c.Write(t.Context(), websocket.MessageText, []byte("hello")); err != nil {
							t.Fatal(err)
						}
						if _, _, err := c.Read(t.Context()); err != nil {
							t.Fatal(err)
						}
						if err := c.Write(t.Context(), websocket.MessageText, []byte{0, 1, 2, 255}); err != nil {
							t.Fatal(err)
						}
						if _, _, err := c.Read(t.Context()); websocket.CloseStatus(err) != websocket.StatusPolicyViolation {
							t.Fatalf("Read() = %v, want policy violation", err)
						}
					},
					want: "websocketrecord: %s:3: client message differs at byte 4:\n" +
						`  want binary (4 bytes) "\x00\x01\x02\xff"` + "\n" +
						`  got  text (4 bytes) "\x00\x01\x02\xff"`,
				},
				{
					name: "client_stopped",
					client: func(t *testing.T, c *websocket.Conn) {
						if err := c.Write(t.Context(), websocket.MessageText, []byte("hello")); err != nil {
							t.Fatal(err)
						}
						if _, _, err := c.Read(t.Context()); err != nil {
							t.Fatal(err)
						}
						if err := c.Close(websocket.StatusNormalClosure, ""); err != nil {
							t.Fatal(err)
						}
					},
					want:    `websocketrecord: %s:3: client stopped before sending binary (4 bytes) "\x00\x01\x02\xff": `,
					stopped: websocket.StatusNormalClosure,
				},
				{
					name:    "excerpt",
					fixture: `{"dir":">","msg":"` + long + `"}` + "\n",
					client: func(t *testing.T, c *websocket.Conn) {
						if err := c.Write(t.Context(), websocket.MessageText, []byte(strings.Replace(long, "b", "x", 1))); err != nil {
							t.Fatal(err)
						}
						if _, _, err := c.Read(t.Context()); websocket.CloseStatus(err) != websocket.StatusPolicyViolation {
							t.Fatalf("Read() = %v, want policy violation", err)
						}
					},
					want: "websocketrecord: %s:1: client message differs at byte 200:\n" +
						`  want text (401 bytes) …"` + strings.Repeat("a", 80) + "b" + strings.Repeat("c", 79) + `"…` + "\n" +
						`  got  text (401 bytes) …"` + strings.Repeat("a", 80) + "x" + strings.Repeat("c", 79) + `"…`,
				},
				{
					name: "after_last_line",
					client: func(t *testing.T, c *websocket.Conn) {
						for _, m := range []struct {
							typ  websocket.MessageType
							data []byte
						}{
							{websocket.MessageText, []byte("hello")},
							{websocket.MessageBinary, []byte{0, 1, 2, 255}},
						} {
							if err := c.Write(t.Context(), m.typ, m.data); err != nil {
								t.Fatal(err)
							}
							if _, _, err := c.Read(t.Context()); err != nil {
								t.Fatal(err)
							}
						}
						if err := c.Write(t.Context(), websocket.MessageText, []byte("extra")); err != nil {
							t.Fatal(err)
						}
						if _, _, err := c.Read(t.Context()); websocket.CloseStatus(err) != websocket.StatusPolicyViolation {
							t.Fatalf("Read() = %v, want policy violation", err)
						}
					},
					want: `websocketrecord: %s:4: client sent a message after the last line: text (5 bytes) "extra"`,
				},
				{
					name: "no_client",
					want: `websocketrecord: %s:1: client stopped before sending text (5 bytes) "hello": no client connected`,
				},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()

					path := filepath.Join(t.TempDir(), "test")
					data := fixture
					if tc.fixture != "" {
						data = tc.fixture
					}
					if err := os.WriteFile(path+".ndjson", []byte(data), 0o600); err != nil {
						t.Fatal(err)
					}
					rec := newRecorder(t, path, "")
					if tc.client != nil {
						c, _, err := websocket.Dial(t.Context(), rec.WSURL(), nil) //nolint:bodyclose // coder/websocket owns the response body.
						if err != nil {
							t.Fatal(err)
						}
						t.Cleanup(func() { _ = c.CloseNow() })
						tc.client(t, c)
					}
					err := rec.Close()
					want := fmt.Sprintf(tc.want, path+".ndjson")
					if tc.stopped != 0 {
						if !strings.HasPrefix(fmt.Sprint(err), want) || websocket.CloseStatus(err) != tc.stopped {
							t.Fatalf("Close() = %v\nwant %s<%v>", err, want, tc.stopped)
						}
					} else if fmt.Sprint(err) != want {
						t.Fatalf("Close() = %v\nwant %s", err, want)
					}
				})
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
