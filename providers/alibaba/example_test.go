// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Example usage of the Alibaba provider.

package alibaba_test

import (
	"context"
	"fmt"
	"log"
	"time"

	"github.com/maruel/genai"
	"github.com/maruel/genai/providers/alibaba"
)

func ExampleClient_ConnectRealtime() {
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()

	// BackendIntl selects the Singapore endpoint and DASHSCOPE_API_KEY_INTL.
	c, err := alibaba.New(ctx, alibaba.BackendIntl, genai.ProviderOptionModel("qwen-audio-3.1-realtime-flash"))
	if c != nil {
		defer func() {
			if err := c.Close(); err != nil {
				log.Print(err)
			}
		}()
	}
	if err != nil {
		log.Print(err)
		return
	}

	s, err := c.ConnectRealtime(ctx, genai.Modalities{genai.ModalityText})
	if err != nil {
		log.Print(err)
		return
	}
	defer func() {
		if err := s.Close(); err != nil {
			log.Print(err)
		}
	}()
	if err := s.Send(ctx, genai.RealtimeInputContent{Text: "Say hello.", Generate: true}); err != nil {
		log.Print(err)
		return
	}
	for e, err := range s.Receive(ctx) {
		switch {
		case err != nil:
			log.Print(err)
			return
		case e.Error != nil:
			log.Print(e.Error)
			return
		case e.Kind == genai.RealtimeEventContentText && e.Content.Final:
			fmt.Println(e.Content.Text)
		case e.Kind == genai.RealtimeEventTurnDone:
			return
		}
	}
}
