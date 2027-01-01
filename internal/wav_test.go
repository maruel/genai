// Copyright 2027 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for WAV encoding.

package internal

import (
	"testing"

	"github.com/google/go-cmp/cmp"
)

func TestEncodePCM16WAV(t *testing.T) {
	t.Parallel()

	t.Run("valid", func(t *testing.T) {
		t.Parallel()

		got, err := EncodePCM16WAV([]byte{1, 0, 2, 0}, 24000, 2)
		if err != nil {
			t.Fatal(err)
		}
		want := "RIFF\x28\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x02\x00\xc0\x5d\x00\x00\x00\x77\x01\x00\x04\x00\x10\x00data\x04\x00\x00\x00\x01\x00\x02\x00"
		if diff := cmp.Diff([]byte(want), got); diff != "" {
			t.Fatal(diff)
		}
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()

		for _, tc := range []struct {
			name           string
			pcm            []byte
			rate, channels int
			want           string
		}{
			{"empty", nil, 16000, 1, "WAV data must not be empty"},
			{"partial sample", []byte{0, 0}, 16000, 2, "WAV data must contain complete PCM16 samples"},
			{"zero rate", []byte{0, 0}, 0, 1, "WAV sample rate must be positive and fit the header"},
			{"zero channels", []byte{0, 0}, 16000, 0, "WAV channel count must be positive and fit the header"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()

				if _, err := EncodePCM16WAV(tc.pcm, tc.rate, tc.channels); err == nil || err.Error() != tc.want {
					t.Fatalf("got %v, want %q", err, tc.want)
				}
			})
		}
	})
}
