// Copyright 2027 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// WAV encoding of raw PCM samples

package internal

import (
	"encoding/binary"
	"errors"
	"math"
	"slices"
)

// EncodePCM16WAV returns a WAV containing the interleaved signed 16-bit
// little-endian samples in pcm.
func EncodePCM16WAV(pcm []byte, rate, channels int) ([]byte, error) {
	const (
		headerSize = 44
		formatPCM  = 1
	)
	if channels <= 0 || channels > math.MaxUint16/2 {
		return nil, errors.New("WAV channel count must be positive and fit the header")
	}
	frame := 2 * channels
	if rate <= 0 || int64(rate) > math.MaxUint32/int64(frame) {
		return nil, errors.New("WAV sample rate must be positive and fit the header")
	}
	if len(pcm) == 0 {
		return nil, errors.New("WAV data must not be empty")
	}
	if int64(len(pcm)) > math.MaxUint32-headerSize {
		return nil, errors.New("WAV data exceeds the RIFF size limit")
	}
	if len(pcm)%frame != 0 {
		return nil, errors.New("WAV data must contain complete PCM16 samples")
	}
	le := binary.LittleEndian
	out := slices.Grow([]byte("RIFF"), headerSize+len(pcm))
	out = le.AppendUint32(out, uint32(headerSize-8+len(pcm))) //nolint:gosec // Bounded by the size check above.
	out = append(out, "WAVEfmt "...)
	out = le.AppendUint32(out, 16)
	out = le.AppendUint16(out, formatPCM)
	out = le.AppendUint16(out, uint16(channels))
	out = le.AppendUint32(out, uint32(rate))       //nolint:gosec // Bounded by the rate check above.
	out = le.AppendUint32(out, uint32(rate*frame)) //nolint:gosec // Bounded by the rate check above.
	out = le.AppendUint16(out, uint16(frame))
	out = le.AppendUint16(out, 16)
	out = append(out, "data"...)
	out = le.AppendUint32(out, uint32(len(pcm))) //nolint:gosec // Bounded by the size check above.
	return append(out, pcm...), nil
}
