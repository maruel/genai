// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the wait of Close on running Receive iterations.

package realtime

import (
	"context"
	"testing"
	"testing/synctest"
	"time"
)

func TestReceivers(t *testing.T) {
	t.Parallel()
	synctest.Test(t, func(t *testing.T) {
		var r Receivers
		start := time.Now()
		wait := func(want time.Duration) {
			ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
			defer cancel()
			begin := time.Since(start)
			r.Wait(ctx)
			if d := time.Since(start) - begin; d != want {
				t.Fatalf("waited %s, want %s", d, want)
			}
		}
		wait(0)
		time.AfterFunc(2*time.Second, r.Start())
		wait(2 * time.Second)
		// A later iteration is waited for again, up to the context.
		c := r.Start()
		wait(10 * time.Second)
		c()
		wait(0)
	})
}
