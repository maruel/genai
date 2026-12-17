// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the base package.

package base

import (
	"bytes"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"net/http"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/maruel/httpjson"

	"github.com/maruel/genai"
	"github.com/maruel/genai/internal"
)

func TestCheckDuplicateGenOptions(t *testing.T) {
	t.Parallel()

	t.Run("duplicate", func(t *testing.T) {
		t.Parallel()

		opts := []genai.GenOption{
			genai.GenOptionSeed(1),
			genai.GenOptionSeed(2),
		}
		if err := CheckDuplicateGenOptions(opts); err == nil {
			t.Fatal("expected error for duplicate option")
		}
	})
	t.Run("empty", func(t *testing.T) {
		t.Parallel()

		if err := CheckDuplicateGenOptions(nil); err != nil {
			t.Fatal(err)
		}
	})
}

func TestCheckDuplicateProviderOptions(t *testing.T) {
	t.Parallel()

	t.Run("duplicate", func(t *testing.T) {
		t.Parallel()

		opts := []genai.ProviderOption{
			genai.ProviderOptionModel("model1"),
			genai.ProviderOptionModel("model2"),
		}
		if err := CheckDuplicateProviderOptions(opts); err == nil {
			t.Fatal("expected error for duplicate option")
		}
	})
	t.Run("empty", func(t *testing.T) {
		t.Parallel()

		if err := CheckDuplicateProviderOptions(nil); err != nil {
			t.Fatal(err)
		}
	})
}

func TestTimeS(t *testing.T) {
	t.Parallel()

	t.Run("AsTime", func(t *testing.T) {
		t.Parallel()

		tests := []struct {
			name string
			in   TimeS
			want time.Time
		}{
			{
				name: "fractional seconds round to milliseconds",
				in:   TimeS(1234567890.1235),
				want: time.Unix(1234567890, 124*time.Millisecond.Nanoseconds()).UTC(),
			},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				t.Parallel()

				if got := tt.in.AsTime(); got != tt.want {
					t.Errorf("AsTime() = %v, want %v", got, tt.want)
				}
			})
		}
	})
	t.Run("IsZero", func(t *testing.T) {
		t.Parallel()

		t.Run("omitzero", func(t *testing.T) {
			t.Parallel()

			type payload struct {
				CreatedAt TimeS `json:"createdAt,omitzero"`
			}
			got, err := json.Marshal(payload{})
			if err != nil {
				t.Fatal(err)
			}
			if string(got) != `{}` {
				t.Fatalf("Marshal() = %s, want {}", got)
			}
		})
	})
}

func TestTimeMS(t *testing.T) {
	t.Parallel()

	t.Run("AsTime", func(t *testing.T) {
		t.Parallel()

		tests := []struct {
			name string
			in   TimeMS
			want time.Time
		}{
			{
				name: "fractional milliseconds round to milliseconds",
				in:   TimeMS(1780832660165.5),
				want: time.Date(2026, 6, 7, 11, 44, 20, 166000000, time.UTC),
			},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				t.Parallel()

				if got := tt.in.AsTime(); got != tt.want {
					t.Errorf("AsTime() = %v, want %v", got, tt.want)
				}
			})
		}
	})
	t.Run("IsZero", func(t *testing.T) {
		t.Parallel()

		t.Run("omitzero", func(t *testing.T) {
			t.Parallel()

			type payload struct {
				StartedAt TimeMS `json:"startedAtMs,omitzero"`
			}
			got, err := json.Marshal(payload{})
			if err != nil {
				t.Fatal(err)
			}
			if string(got) != `{}` {
				t.Fatalf("Marshal() = %s, want {}", got)
			}
		})
	})
}

func TestDurationMS(t *testing.T) {
	t.Parallel()

	t.Run("AsDuration", func(t *testing.T) {
		t.Parallel()

		tests := []struct {
			name string
			in   DurationMS
			want time.Duration
		}{
			{
				name: "sub nanosecond truncates",
				in:   DurationMS(1.0000009),
				want: time.Millisecond,
			},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				t.Parallel()

				if got := tt.in.AsDuration(); got != tt.want {
					t.Errorf("AsDuration() = %v, want %v", got, tt.want)
				}
			})
		}
	})
}

func TestDurationS(t *testing.T) {
	t.Parallel()

	t.Run("AsDuration", func(t *testing.T) {
		t.Parallel()

		tests := []struct {
			name string
			in   DurationS
			want time.Duration
		}{
			{
				name: "sub nanosecond truncates",
				in:   DurationS(1.0000000009),
				want: time.Second,
			},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				t.Parallel()

				if got := tt.in.AsDuration(); got != tt.want {
					t.Errorf("AsDuration() = %v, want %v", got, tt.want)
				}
			})
		}
	})
}

//nolint:paralleltest // Tests that toggle the process-wide internal.BeLenient run sequentially.
func TestUnknown(t *testing.T) {
	old := internal.BeLenient
	t.Cleanup(func() { internal.BeLenient = old })
	for _, lenient := range []bool{false, true} {
		t.Run(fmt.Sprintf("lenient=%t", lenient), func(t *testing.T) {
			internal.BeLenient = lenient
			for _, tc := range []struct {
				name  string
				value string
				empty bool
			}{
				{"null", "null", true},
				{"object", "{}", true},
				{"whitespace", " { \n\t } ", true},
				{"populated_object", `{"new":1}`, false},
				{"array", "[]", false},
				{"string", `""`, false},
				{"number", "0", false},
				{"boolean", "false", false},
			} {
				t.Run(tc.name, func(t *testing.T) {
					var u Unknown
					defer func() {
						v := recover()
						if want := !lenient && !tc.empty; (v != nil) != want {
							t.Fatalf("panic = %v, want panic %t", v, want)
						}
					}()
					b := []byte(tc.value)
					if err := json.Unmarshal(b, &u); err != nil {
						t.Fatal(err)
					}
					want := string(bytes.TrimSpace(b))
					if want == "null" {
						want = ""
					}
					b[0] = 'x'
					if string(u) != want {
						t.Fatalf("value = %s, want %s", u, want)
					}
					out, err := json.Marshal(u)
					if err != nil {
						t.Fatal(err)
					}
					compact := jsontext.Value(tc.value)
					if err := compact.Compact(); err != nil {
						t.Fatal(err)
					}
					if string(out) != compact.String() {
						t.Fatalf("round trip = %s, want %s", out, compact.String())
					}
				})
			}
		})
	}
}

func TestNotImplemented(t *testing.T) {
	t.Parallel()

	t.Run("ConnectRealtime", func(t *testing.T) {
		t.Parallel()

		p := NotImplemented{}
		if p.Capabilities().Realtime {
			t.Fatal("fallback advertises realtime implementation")
		}
		for _, cfg := range [][]genai.RealtimeOption{nil, {genai.RealtimeOptionInstructions("hello")}} {
			s, err := p.ConnectRealtime(t.Context(), append([]genai.RealtimeOption{}, cfg...)...,
			)
			if _, ok := errors.AsType[*ErrNotSupported](err); !ok || s != nil {
				t.Fatalf("session %+v, error %v", s, err)
			}
		}
	})
	t.Run("Embed", func(t *testing.T) {
		t.Parallel()

		p := NotImplemented{}
		if p.Capabilities().Embed {
			t.Fatal("fallback advertises embedding implementation")
		}
		for _, in := range []*genai.EmbeddingRequest{nil, {Inputs: []genai.Request{{Text: "hello"}}}} {
			out, err := p.Embed(t.Context(), in)
			if _, ok := errors.AsType[*ErrNotSupported](err); !ok || out != nil {
				t.Fatalf("got %+v, %v", out, err)
			}
		}
	})
}

func TestProviderBase(t *testing.T) {
	t.Parallel()

	t.Run("DecodeError", func(t *testing.T) {
		t.Parallel()

		t.Run("oversized response", func(t *testing.T) {
			t.Parallel()

			body := &errorResponseBody{Reader: strings.NewReader(strings.Repeat("x", 2<<20))}
			c := ProviderBase[*decodeAPIError]{}
			err := c.DecodeError("https://example.test", &http.Response{
				StatusCode: http.StatusTooManyRequests,
				Header:     http.Header{"Retry-After": {"30"}},
				Body:       body,
			})
			herr, ok := errors.AsType[*httpjson.Error](err)
			if !ok || herr.StatusCode != http.StatusTooManyRequests {
				t.Fatalf("HTTP error type/status = %T", err)
			}
			if string(herr.ResponseBody) != strings.Repeat("x", 1<<20) {
				t.Fatalf("diagnostic prefix length = %d", len(herr.ResponseBody))
			}
			if body.read != (1<<20)+1 || !body.closed {
				t.Fatalf("body read = %d, closed = %t", body.read, body.closed)
			}
			if c.LastResponseHeaders().Get("Retry-After") != "30" || herr.Header.Get("Retry-After") != "30" {
				t.Fatal("response headers were lost")
			}
		})
		t.Run("headers", func(t *testing.T) {
			t.Parallel()

			// Required behavior: a rate-limited caller reads Retry-After from the error. No recording asserts it.
			c := ProviderBase[*decodeAPIError]{}
			err := c.DecodeError("https://example.test", &http.Response{
				StatusCode: http.StatusTooManyRequests,
				Header:     http.Header{"Retry-After": {"30"}},
				Body:       io.NopCloser(strings.NewReader("slow down")),
			})
			if herr, ok := errors.AsType[*httpjson.Error](err); !ok || herr.Header.Get("Retry-After") != "30" {
				t.Fatalf("error %v has no Retry-After", err)
			}
		})
	})
}

type errorResponseBody struct {
	io.Reader

	read   int
	closed bool
}

func (b *errorResponseBody) Read(p []byte) (int, error) {
	n, err := b.Reader.Read(p)
	b.read += n
	return n, err
}

func (b *errorResponseBody) Close() error {
	b.closed = true
	return nil
}

// TestDecodeResponse preserves successful HTTP error envelopes and custom decode failures.
func TestDecodeResponse(t *testing.T) {
	t.Parallel()

	for _, lenient := range []bool{false, true} {
		t.Run(strconv.FormatBool(lenient), func(t *testing.T) {
			t.Parallel()

			c := ProviderBase[*decodeAPIError]{Lenient: lenient}
			for _, tc := range []decodeResponseCase{{"custom vector error", `{"vector":"invalid"}`, false}, {"HTTP 200 API error", `{"error":"API failed"}`, true}} {
				t.Run(tc.name, func(t *testing.T) {
					var out decodeResponseOutput
					resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(tc.body))}
					err := c.DecodeResponse(resp, "http://test", &out)
					if tc.api {
						er, ok := errors.AsType[*decodeAPIError](err)
						if !ok || er.Error() != "API failed" {
							t.Fatalf("API error: %v", err)
						}
					} else if err == nil || !strings.Contains(err.Error(), "invalid vector") {
						t.Fatalf("decode error: %v", err)
					}
				})
			}
		})
	}
}

type decodeResponseCase struct {
	name, body string
	api        bool
}
type decodeResponseOutput struct {
	Vector decodeFailVector `json:"vector"`
}
type decodeFailVector []float32

func (*decodeFailVector) UnmarshalJSON([]byte) error { return errors.New("invalid vector") }

type decodeAPIError struct {
	ErrorVal string `json:"error"`
}

func (e *decodeAPIError) Error() string  { return e.ErrorVal }
func (*decodeAPIError) IsAPIError() bool { return true }

func TestEmbeddingVector(t *testing.T) {
	t.Parallel()

	t.Run("UnmarshalJSONFrom", func(t *testing.T) {
		t.Parallel()

		t.Run("error", func(t *testing.T) {
			t.Parallel()

			for _, tc := range []embeddingVectorDecodeCase{{"null", `null`}, {"boolean", `true`}, {"invalid array element", `["bad"]`}} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()

					v := EmbeddingVector{7}
					if err := json.Unmarshal([]byte(tc.body), &v); err == nil || v != nil {
						t.Fatalf("vector %+v, error %v", v, err)
					}
				})
			}
		})
		t.Run("valid", func(t *testing.T) {
			t.Parallel()

			var v EmbeddingVector
			if err := json.Unmarshal([]byte(`"AACAPwAAQMA="`), &v); err != nil {
				t.Fatal(err)
			}
			runtime.GC()
			if !slices.Equal(v, EmbeddingVector{1, -3}) {
				t.Fatalf("values %+v", v)
			}
		})
	})
}

type embeddingVectorDecodeCase struct{ name, body string }

func TestNullable(t *testing.T) {
	t.Parallel()
	type wrapper struct {
		V Nullable[string] `json:"v,omitzero"`
	}
	v := "x"
	for _, tc := range []struct {
		name string
		in   wrapper
		want string
	}{
		{"absent", wrapper{}, `{}`},
		{"null", wrapper{V: Nullable[string]{Set: true}}, `{"v":null}`},
		{"value", wrapper{V: Nullable[string]{Set: true, Value: &v}}, `{"v":"x"}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			b, err := json.Marshal(&tc.in)
			if err != nil {
				t.Fatal(err)
			}
			if string(b) != tc.want {
				t.Fatalf("%s != %s", b, tc.want)
			}
		})
	}
}
