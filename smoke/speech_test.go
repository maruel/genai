// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for realtime speech audio helpers.

package smoke

import (
	"bytes"
	"context"
	"encoding/binary"
	"slices"
	"testing"

	"github.com/maruel/genai/scoreboard"
)

func TestResamplePCM16(t *testing.T) {
	t.Parallel()

	t.Run("valid", func(t *testing.T) {
		t.Parallel()

		in := pcm16(0, 1000, 2000, 3000)
		got, err := ResamplePCM16(in, 2, 1)
		if err != nil {
			t.Fatal(err)
		}
		if want := pcm16(0, 2000); !slices.Equal(got, want) {
			t.Fatalf("got %v, want %v", pcmSamples(got), pcmSamples(want))
		}

		got, err = ResamplePCM16(in, 1, 2)
		if err != nil {
			t.Fatal(err)
		}
		if want := pcm16(0, 500, 1000, 1500, 2000, 2500, 3000, 3000); !slices.Equal(got, want) {
			t.Fatalf("got %v, want %v", pcmSamples(got), pcmSamples(want))
		}

		if got, err = ResamplePCM16(nil, 32000, 16000); err != nil || len(got) != 0 {
			t.Fatalf("empty: got %v, err=%v", got, err)
		}
	})

	t.Run("error", func(t *testing.T) {
		t.Parallel()

		for _, tc := range []struct {
			name     string
			in       []byte
			from, to int
		}{
			{"rates", nil, 0, 16000},
			{"negative rate", nil, 16000, -1},
			{"partial sample", []byte{0}, 16000, 24000},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()

				if _, err := ResamplePCM16(tc.in, tc.from, tc.to); err == nil {
					t.Fatal("accepted invalid input")
				}
			})
		}
	})
}

func TestSpeech(t *testing.T) {
	t.Parallel()

	t.Run("valid", func(t *testing.T) {
		t.Parallel()

		for _, fixture := range []speechFixture{speechFixtureCode, speechFixtureOrange} {
			for _, rate := range []int{8000, 16000, 24000} {
				got, err := speech(t.Context(), fixture, rate)
				if err != nil {
					t.Fatalf("fixture=%q rate=%d: %v", fixture, rate, err)
				}
				if len(got) == 0 || len(got)%2 != 0 {
					t.Fatalf("fixture=%q rate=%d: %d bytes", fixture, rate, len(got))
				}
			}
		}
	})

	t.Run("error", func(t *testing.T) {
		t.Parallel()

		if _, err := speech(t.Context(), speechFixture("unknown"), 16000); err == nil {
			t.Fatal("accepted unknown fixture")
		}
		if _, err := speech(t.Context(), speechFixtureOrange, 0); err == nil {
			t.Fatal("accepted zero rate")
		}
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		if _, err := speech(ctx, speechFixtureOrange, 16000); err == nil {
			t.Fatal("accepted canceled context")
		}
	})
}

func TestDecodePCM16WAV(t *testing.T) {
	t.Parallel()

	raw, err := EncodePCM16WAV([]byte{0, 0, 1, 0, 255, 255}, 16000)
	if err != nil {
		t.Fatal(err)
	}

	t.Run("valid", func(t *testing.T) {
		t.Parallel()

		got, rate, err := DecodePCM16WAV(raw)
		if err != nil {
			t.Fatal(err)
		}
		if rate != 16000 || len(got) == 0 || len(got)%2 != 0 {
			t.Fatalf("rate=%d bytes=%d", rate, len(got))
		}
	})

	t.Run("error", func(t *testing.T) {
		t.Parallel()

		chunkOffset := func(id string) int {
			i := bytes.Index(raw[12:], []byte(id))
			if i < 0 {
				t.Fatalf("missing %q chunk", id)
			}
			return 12 + i
		}
		tests := map[string][]byte{
			"not RIFF": func() []byte {
				b := slices.Clone(raw)
				copy(b, "NOPE")
				return b
			}(),
			"wrong RIFF size": func() []byte {
				b := slices.Clone(raw)
				binary.LittleEndian.PutUint32(b[4:8], 4)
				return b
			}(),
			"trailing data": append(slices.Clone(raw), 0),
			"truncated chunk header": func() []byte {
				b := slices.Clone(raw[:len(raw)-2])
				binary.LittleEndian.PutUint32(b[4:8], uint32(len(b)-8)) //nolint:gosec // Test fixture sizes fit.
				return b
			}(),
			"truncated chunk": func() []byte {
				b := slices.Clone(raw)
				binary.LittleEndian.PutUint32(b[chunkOffset("data")+4:], uint32(len(b))) //nolint:gosec // Test fixture sizes fit.
				return b
			}(),
		}
		for name, b := range tests {
			t.Run(name, func(t *testing.T) {
				t.Parallel()

				if _, _, err := DecodePCM16WAV(b); err == nil {
					t.Fatal("accepted invalid WAV")
				}
			})
		}
	})
}

func TestEncodePCM16WAV(t *testing.T) {
	t.Parallel()

	testEncodePCM16(t, EncodePCM16WAV, DecodePCM16WAV)
}

func TestDecodePCM16FLAC(t *testing.T) {
	t.Parallel()

	raw, err := scoreboard.TestdataFiles.ReadFile("testdata/speech/orange-24000.flac")
	if err != nil {
		t.Fatal(err)
	}

	t.Run("valid", func(t *testing.T) {
		t.Parallel()

		got, rate, err := DecodePCM16FLAC(raw)
		if err != nil {
			t.Fatal(err)
		}
		if rate != 24000 || len(got) == 0 || len(got)%2 != 0 {
			t.Fatalf("rate=%d bytes=%d", rate, len(got))
		}
	})

	t.Run("round trip", func(t *testing.T) {
		t.Parallel()

		want, rate, err := DecodePCM16FLAC(raw)
		if err != nil {
			t.Fatal(err)
		}
		encoded, err := EncodePCM16FLAC(want, rate)
		if err != nil {
			t.Fatal(err)
		}
		got, gotRate, err := DecodePCM16FLAC(encoded)
		if err != nil {
			t.Fatal(err)
		}
		if gotRate != rate || !slices.Equal(got, want) {
			t.Fatalf("rate=%d bytes=%d, want rate=%d bytes=%d", gotRate, len(got), rate, len(want))
		}
	})

	t.Run("error", func(t *testing.T) {
		t.Parallel()

		for _, b := range [][]byte{
			nil,
			[]byte("not FLAC"),
			raw[:len(raw)/2],
		} {
			if _, _, err := DecodePCM16FLAC(b); err == nil {
				t.Fatal("accepted invalid FLAC")
			}
		}
	})
}

func TestEncodePCM16FLAC(t *testing.T) {
	t.Parallel()

	testEncodePCM16(t, EncodePCM16FLAC, DecodePCM16FLAC)
}

// testEncodePCM16 checks that decode reverses encode and that encode rejects
// invalid input.
func testEncodePCM16(t *testing.T, encode func([]byte, int) ([]byte, error), decode func([]byte) ([]byte, int, error)) {
	pcm := []byte{0, 0, 1, 0, 255, 255}
	raw, err := encode(pcm, 16000)
	if err != nil {
		t.Fatal(err)
	}
	got, rate, err := decode(raw)
	if err != nil {
		t.Fatal(err)
	}
	if rate != 16000 || !slices.Equal(got, pcm) {
		t.Fatalf("rate=%d data=%v", rate, got)
	}

	for _, tc := range []struct {
		name string
		pcm  []byte
		rate int
	}{
		{name: "empty", rate: 16000},
		{name: "partial sample", pcm: []byte{0}, rate: 16000},
		{name: "zero rate", pcm: pcm},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			if _, err := encode(tc.pcm, tc.rate); err == nil {
				t.Fatal("accepted invalid input")
			}
		})
	}
}

func pcm16(samples ...int16) []byte {
	out := make([]byte, len(samples)*2)
	for i, s := range samples {
		binary.LittleEndian.PutUint16(out[i*2:], uint16(s)) //nolint:gosec // Test fixture sizes fit.
	}
	return out
}

func pcmSamples(in []byte) []int16 {
	out := make([]int16, len(in)/2)
	for i := range out {
		out[i] = int16(binary.LittleEndian.Uint16(in[i*2:])) //nolint:gosec // Test fixture sizes fit.
	}
	return out
}
