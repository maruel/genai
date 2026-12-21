// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Lets a session's Close wait until Receive delivered the provider's last events.

package realtime

import (
	"context"
	"sync"
)

// Receivers tracks the running Receive iteration of a session, which allows one
// at a time. A provider reports the final usage in answer to the session's end,
// and only Receive reads it: Close ends the session, waits, then drops the
// connection. The zero value is ready to use.
type Receivers struct {
	mu sync.Mutex
	// idle is closed once the iteration ends; nil while none runs.
	idle chan struct{}
}

// Start records a Receive iteration until the returned function runs.
func (r *Receivers) Start() (done func()) {
	idle := make(chan struct{})
	r.mu.Lock()
	r.idle = idle
	r.mu.Unlock()
	return func() {
		r.mu.Lock()
		r.idle = nil
		r.mu.Unlock()
		close(idle)
	}
}

// Wait returns once no Receive iteration runs, or ctx ends. An iteration ends
// when its caller handled the last event, so a caller that closes the session
// from within its own iteration waits for ctx.
func (r *Receivers) Wait(ctx context.Context) {
	r.mu.Lock()
	idle := r.idle
	r.mu.Unlock()
	if idle == nil {
		return
	}
	select {
	case <-idle:
	case <-ctx.Done():
	}
}
