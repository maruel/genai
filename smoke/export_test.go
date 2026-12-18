// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Shortens the realtime async-tool wait for scripted sessions.

package smoke

import "time"

func init() {
	// Scripted sessions deliver every event at once; a short wait keeps the
	// sessions that hold the tool turn fast. Tests of the wait use synctest.
	realtimeAsyncToolWait = 10 * time.Millisecond
	realtimeAsyncToolReplayWait = 10 * time.Millisecond
}
